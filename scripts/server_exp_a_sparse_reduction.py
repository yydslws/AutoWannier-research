#!/usr/bin/env python3
"""Direction A cluster benchmark: DeepH-native sparse S-metric low-energy reduction.

Evaluates W(k)^dagger S(k) W(k) = I and H_eff(k) = W(k)^dagger H_DeepH(k) W(k)
across small, medium, and large-scale non-orthogonal DeepH systems (n_ao = 26..1924)
without forming dense O(n_ao^2) arrays or O(n_ao^3) Lowdin S^(1/2) decompositions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_ROOT = REPO_ROOT / "autowannier_prototype"
if str(PROTO_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTO_ROOT))

from aw_next.adapters.deeph import DeepHAdapter  # noqa: E402
from aw_next.backends.external import cross_validate_ao_vs_wannier  # noqa: E402
from aw_next.model import WannierModel  # noqa: E402
from aw_next.properties import compute_property  # noqa: E402
from aw_next.properties.registry import json_sanitize  # noqa: E402
from aw_next.reduction import reduce_deeph_hamiltonian  # noqa: E402

DEFAULT_W003_CASES = [
    # (name, path, num_wann, kmesh, halfwidth_eV, num_band, opt_iters, mode)
    ("hBN", "/home/public/dftcourse3/liwensheng/autowannier-data/plus-six-gate-seven-20261122/dft/hBN/preprocessed", 8, (8, 8, 1), 3.0, 26, 200, "standard"),
    ("MoS2", "/home/public/dftcourse3/liwensheng/autowannier-data/frozen-scdm-extension-20261119/incoming/MoS2", 11, (8, 8, 1), 1.5, 40, 200, "standard"),
    ("Si", "/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task5-3d/dft/Si/preprocessed", 8, (6, 6, 6), 2.0, 26, 200, "standard"),
    ("GaP", "/home/public/dftcourse3/liwensheng/autowannier-data/p3-pos-berry/GaP-deeph-v1", 8, (6, 6, 6), 2.0, 39, 200, "standard"),
    ("Si63", "/home/public/dftcourse3/liwensheng/autowannier-data/large-system-compare-20261202/Si63/deeph-new", 8, (2, 2, 2), 1.0, 32, 120, "large"),
    ("TBG76", "/home/public/dftcourse3/liwensheng/autowannier-data/window-1206/TBG76/input", 8, (3, 3, 1), 0.6, 24, 120, "moire"),
    ("TBG148", "/home/public/dftcourse3/liwensheng/autowannier-data/large-system-compare-20261202/TBG148/preprocessed", 8, (3, 3, 1), 0.6, 24, 120, "moire"),
]


def run_case(
    name: str,
    path: Path,
    num_wann: int,
    kmesh: tuple[int, int, int],
    halfwidth_eV: float,
    num_band: int,
    opt_iters: int,
    case_kind: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not path.is_dir():
        return {"name": name, "status": "missing_input", "path": str(path)}
    try:
        ir = DeepHAdapter.load(path)
        nb_use = min(int(num_band), ir.n_ao)
        backend_name = "sparse_shift_invert" if ir.n_ao > 512 else "dense_scipy"
        res = reduce_deeph_hamiltonian(
            ir,
            num_wann=num_wann,
            kmesh=kmesh,
            target_halfwidth_eV=halfwidth_eV,
            num_band=nb_use,
            backend_name=backend_name,
            optimize_mode="joint_manifold",
            opt_iters=opt_iters,
            opt_seconds=120.0,
            validate_offgrid=True,
            n_offgrid_k=6 if ir.n_ao > 512 else 12,
            benchmark_speedup=True,
        )
        entry: dict[str, Any] = {
            "name": name,
            "case_kind": case_kind,
            "path": str(path),
            "status": "ok",
            "audit": res.to_summary_dict(),
        }

        # Downstream property fidelity check on unit-cell systems (AO vs Reduced Wannier)
        if ir.n_ao <= 256 and ir.fermi_energy_eV is not None:
            ao_model = WannierModel.from_tight_binding_ir(ir)
            win = tuple(res.audit["target_window_eV"])
            cv_mesh = [8 if ax else 1 for ax in res.model.periodic_axes]
            cv = cross_validate_ao_vs_wannier(
                ao_model,
                res.model,
                properties=("bands", "band_edges_and_gaps", "dos"),
                kmesh=cv_mesh,
                window_eV=win,
            )
            entry["ao_vs_reduced_properties"] = cv

        # Flat-band + quantum metric diagnostics on Moire supercells
        if case_kind == "moire":
            fb = compute_property(
                "flat_band_analysis",
                res.model,
                n_flat_bands=min(4, res.model.num_wann),
                fermi_energy_eV=res.model.fermi_energy_eV,
                kmesh=[9, 9, 1],
            )
            qgt = compute_property(
                "quantum_metric_qgt",
                res.model,
                band_indices=list(range(min(4, res.model.num_wann))),
                fermi_energy_eV=res.model.fermi_energy_eV,
                kmesh=[9, 9, 1],
            )
            entry["moire_diagnostics"] = {
                "flat_band": fb.to_dict() if hasattr(fb, "to_dict") else fb,
                "quantum_metric_qgt": qgt.to_dict() if hasattr(qgt, "to_dict") else qgt,
            }

        entry["wall_seconds"] = round(time.perf_counter() - t0, 3)
        return entry
    except Exception as exc:
        return {
            "name": name,
            "path": str(path),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Direction A sparse S-metric DeepH reduction benchmark")
    ap.add_argument("--out-json", required=True, help="Output summary JSON path")
    ap.add_argument("--cases", default=None, help="Comma-separated subset of default case names")
    args = ap.parse_args()

    selected = set(c.strip() for c in args.cases.split(",") if c.strip()) if args.cases else None
    results: list[dict[str, Any]] = []
    for name, pstr, nw, km, hw, nb, iters, kind in DEFAULT_W003_CASES:
        if selected is not None and name not in selected:
            continue
        print(f"[Exp-A] Running {name} (nw={nw}, kmesh={km}, hw={hw}, nb={nb})...", flush=True)
        row = run_case(name, Path(pstr), nw, km, hw, nb, iters, kind)
        a = row.get("audit") or {}
        t = a.get("timing_seconds") or {}
        print(
            f"  -> status={row['status']} n_ao={a.get('n_ao')} nw={a.get('num_wann')} "
            f"ratio={a.get('dim_compression_ratio')} rms={a.get('offgrid_band_rms_meV')} meV "
            f"orth={a.get('max_s_orthonormality_err')} leak={a.get('max_subspace_projector_leakage')} "
            f"speedup={t.get('eval_speedup_factor')}x wall={row.get('wall_seconds')}s",
            flush=True,
        )
        results.append(row)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "direction_a_sparse_s_reduction",
        "n_cases": len(results),
        "n_ok": sum(1 for r in results if r.get("status") == "ok"),
        "results": results,
    }
    out_p.write_text(json.dumps(json_sanitize(payload), indent=2), encoding="utf-8")
    print(f"[Exp-A] Saved summary to {out_p}", flush=True)
    return 0 if payload["n_ok"] == payload["n_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
