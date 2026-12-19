#!/usr/bin/env python3
"""Export, read-back check and band plot of the selected downfolded model (task 09), plus the
final independent off-grid report (only after selection)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adaptive_downfold_core import write_hr_from_blocks
from offgrid_io import load_ao_ref_file
from offgrid_kpoints import eval_wannier_bands, load_hr_dat
from offgrid_metrics import score_offgrid_spectra


def _overlay_path(model_dir: Path, n_sub: int = 8) -> Tuple[np.ndarray, Optional[np.ndarray], List[np.ndarray]]:
    """Dense path through the parent's band-overlay k-points, plus AO spectra at those points."""
    p = model_dir / "bands_overlay.csv"
    if not p.is_file():
        return np.zeros((0, 3)), None, []
    rows = list(csv.DictReader(p.open()))
    ks = np.array([[float(r["kx"]), float(r["ky"]), float(r["kz"])] for r in rows])
    ao = [np.array(sorted(float(v) for k, v in r.items() if k.startswith("ao_b") and v not in ("", None))) for r in rows]
    dense = [ks[0]]
    for a, b in zip(ks[:-1], ks[1:]):
        for t in np.linspace(0.0, 1.0, n_sub + 1)[1:]:
            dense.append((1 - t) * a + t * b)
    return np.array(dense), ks, ao


def export_selected(out_dir: Path, ctx: Dict[str, Any], winner: Dict[str, Any],
                    model: Tuple[np.ndarray, np.ndarray, np.ndarray],
                    parent: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Dict[str, Any]:
    sel = out_dir / "selected"
    sel.mkdir(parents=True, exist_ok=True)
    R, deg, H = model
    cells = [tuple(int(round(x)) for x in row) for row in R]
    hr_p = sel / "wannier90_hr.dat"
    write_hr_from_blocks(hr_p, cells, [int(round(d)) for d in deg], H,
                         comment=f"AutoWannier adaptive downfold: {winner['label']}")
    info = {
        "label": winner["label"], "method": winner["method"], "num_wann": int(H.shape[1]),
        "parent_num_wann": int(ctx["nw"]), "parent_model_dir": ctx["model_dir"],
        "build_kmesh": ctx["kmesh"], "fourier_mesh": winner.get("ov_axes") and
        [m * o if m > 1 else 1 for m, o in zip(ctx["kmesh"], winner["ov_axes"])],
        "hr_cutoff_meV": winner.get("hr_cutoff_meV", 0.0), "nr_blocks": len(cells),
        "lattice_cols_angstrom": None if ctx["lattice_cols"] is None else np.asarray(ctx["lattice_cols"]).tolist(),
        "ef_eV": ctx["ef"], "target_mode": ctx["mode"], "window_eV": ctx["win_abs"],
        "interp_us_per_k": winner["interp_us"],
        "internal": {k: winner.get(k) for k in ("abs_rms_mev", "abs_sp", "abs_ms", "mid_rms_mev", "mid_sp", "mid_ms",
                                               "build_rms_mev", "sel_rms_mev")},
    }
    (sel / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Read back what was written and compare with the in-memory model.
    _, Rb, db, Hb = load_hr_dat(hr_p)
    e_mem = eval_wannier_bands(R, deg, H, ctx["mid_k"])
    e_rb = eval_wannier_bands(Rb, db, Hb, ctx["mid_k"])
    rb_diff = float(np.max(np.abs(e_mem - e_rb))) * 1000.0
    res = {"dir": str(sel), "readback_max_diff_meV": round(rb_diff, 6)}
    dense, ks, ao = _overlay_path(Path(ctx["model_dir"]))
    if len(dense):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ep = eval_wannier_bands(*parent, dense) - ctx["ef"]
            es = eval_wannier_bands(Rb, db, Hb, dense) - ctx["ef"]
            x = np.arange(len(dense))
            xs = x[:: max(1, (len(dense) - 1) // max(1, len(ks) - 1))][: len(ks)]
            lo, hi = (ctx["win_abs"] if ctx["win_abs"] else (float(np.min(es)), float(np.max(es))))
            pad = 0.6 * (hi - lo) + 0.05
            fig, ax = plt.subplots(figsize=(6.4, 4.2))
            ax.plot(x, ep, color="0.65", lw=1.0)
            ax.plot(x, es, color="C3", lw=1.0, ls="--")
            for xi, a in zip(xs, ao):
                a = a - ctx["ef"]
                a = a[(a > lo - ctx["ef"] - pad) & (a < hi - ctx["ef"] + pad)]
                ax.plot(np.full(len(a), xi), a, "k.", ms=3)
            ax.axhspan(lo - ctx["ef"], hi - ctx["ef"], color="C0", alpha=0.08)
            ax.set_ylim(lo - ctx["ef"] - pad, hi - ctx["ef"] + pad)
            ax.set_xticks([])
            ax.set_ylabel("E - E_F (eV)")
            ax.set_title(f"{Path(ctx['model_dir']).name}: parent {ctx['nw']} (grey), "
                         f"{winner['label']} (red dashed), AO (dots)", fontsize=8)
            fig.tight_layout()
            fig.savefig(sel / "bands_selected.png", dpi=150)
            plt.close(fig)
            res["plot"] = str(sel / "bands_selected.png")
        except Exception as err:  # plotting is a convenience; never fail the export
            res["plot_error"] = repr(err)
    return res


def final_offgrid_report(ao_ref_path: Path, ctx: Dict[str, Any], cands: Sequence[Dict[str, Any]],
                         models: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> List[Dict[str, Any]]:
    """Independent off-grid AO metrics for every candidate, computed after the selection."""
    win = ctx["win_abs"] if ctx["mode"] == "energy_window" else None
    ref = load_ao_ref_file(ao_ref_path, target_window_eV=win)
    rows = []
    for c in cands:
        if c["label"] not in models:
            continue
        R, d, H = models[c["label"]]
        sc = score_offgrid_spectra(ref["kpoints"], ref["ao_target_eV"], eval_wannier_bands(R, d, H, ref["kpoints"]),
                                   ctx["ef"], win, ao_full_list=ref.get("ao_full_eV"))
        rows.append({"label": c["label"], "off_rms_mev": round(float(sc["rms_mev"] or 0.0), 4),
                     "off_max_mev": round(float(sc["max_mev"] or 0.0), 4), "off_sp": int(sc["spurious_bands"]),
                     "off_ms": int(sc["missing_bands"]), "off_bnd_esc": sc.get("boundary_escaping_missing")})
    return rows
