#!/usr/bin/env python3
"""Direction C cluster benchmark: Configuration-continuous effective models H_W(eps, u)
and exact gauge-covariant parameter derivatives (with Pulay non-orthogonal terms) on
BOTH DFT and LIVE DeepH-UMM predicted trajectories (AlN / WS2).

Two subcommands:
  prepare --material AlN|WS2 --work-dir <dir>
      Exports POSCARs for all configs in strain, disp, loop trajectories (plus eq).
  analyze --material AlN|WS2 --work-dir <dir> --out-json <file>
      Evaluates Independent vs CRAC-Lowdin vs CRAC-SparseS on BOTH DFT and live DeepH-UMM
      trajectories, measuring:
        - Gauge smoothness (d1_max, d2_max, smoothness_rho, closed-loop holonomy)
        - Exact covariant derivative g_lambda^cov = dH_W/dlambda - [H_W, A_lambda]
        - Non-orthogonal AO Pulay contribution -0.5*{W^H dS W, H_W}
        - Hellmann-Feynman residual diag(U_B^H g_cov U_B) vs d(eps)/dlambda
        - Physical observables: strain band-gap deformation potential dE_g/deps and
          optical phonon e-ph coupling |g_mn| (comparing DFT vs live DeepH-UMM).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as la

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_ROOT = REPO_ROOT / "autowannier_prototype"
if str(PROTO_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTO_ROOT))

from aw_next.adapters.deeph import DeepHAdapter  # noqa: E402
from aw_next.continuous_gauge import (  # noqa: E402
    build_continuous_gauge_trajectory,
    compute_covariant_parameter_derivative,
    trajectory_continuity_metrics,
)
from aw_next.deeph_umm import recompute_fermi_energy_from_occupation  # noqa: E402
from aw_next.interpolation import WannierInterpolator  # noqa: E402
from aw_next.ir import TightBindingIR  # noqa: E402
from aw_next.properties.registry import json_sanitize  # noqa: E402
from aw_next.reduction import bloch_sparse, reduce_deeph_hamiltonian  # noqa: E402
from aw_next.wannier.export import _bloch_to_hr_blocks, compute_ws_cells  # noqa: E402
from aw_next.wannier.kmesh import construct_kmesh  # noqa: E402

CG_DFT_ROOT = Path("/home/public/dftcourse3/liwensheng/autowannier-data/continuous-gauge-20261127/dft")

MATERIAL_SPECS: dict[str, dict[str, Any]] = {
    "AlN": {"num_wann": 8, "kmesh": (4, 4, 1), "win_rel": (-2.5, 2.5), "val_nw": 4, "val_win_rel": (-14.0, 0.0)},
    "WS2": {"num_wann": 11, "kmesh": (4, 4, 1), "win_rel": (-2.0, 2.0), "val_nw": 7, "val_win_rel": (-6.5, 0.0)},
}

Z_TO_SYMBOL = {7: "N", 13: "Al", 16: "S", 74: "W"}


def _write_poscar(source: Path, dest: Path, title: str) -> None:
    elements = np.atleast_1d(np.loadtxt(source / "element.dat", dtype=int))
    lat = np.loadtxt(source / "lat.dat", dtype=np.float64).reshape(3, 3)
    pos = np.loadtxt(source / "site_positions.dat", dtype=np.float64)
    if pos.ndim == 1:
        pos = pos.reshape(3, 1)
    groups = [(int(el), len(list(g))) for el, g in itertools.groupby(elements)]
    with dest.open("w", encoding="utf-8") as fh:
        fh.write(f"{title}\n1.0\n")
        for row in lat.T:
            fh.write(f"  {row[0]:.15f}  {row[1]:.15f}  {row[2]:.15f}\n")
        fh.write(" ".join(Z_TO_SYMBOL[el] for el, _ in groups) + "\n")
        fh.write(" ".join(str(cnt) for _, cnt in groups) + "\n")
        fh.write("Cartesian\n")
        for row in pos.T:
            fh.write(f"  {row[0]:.15f}  {row[1]:.15f}  {row[2]:.15f}\n")


def _load_manifest_trajectories(material: str) -> dict[str, list[dict[str, Any]]]:
    m = json.loads((CG_DFT_ROOT / material / "manifest.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in m["configs"]}
    eq = by_id["eq"]
    strain_cfgs = sorted([c for c in m["configs"] if c["trajectory"] == "strain"] + [eq], key=lambda x: float(x["param"]))
    disp_cfgs = sorted([c for c in m["configs"] if c["trajectory"] == "disp"] + [eq], key=lambda x: float(x["param"]))
    loop_cfgs = sorted([c for c in m["configs"] if c["trajectory"] == "loop"], key=lambda x: float(x["param"]))
    # Close the loop by appending loop_00 at the end (param = 2*pi)
    loop_closed = loop_cfgs + [{**loop_cfgs[0], "param": float(2.0 * np.pi), "_is_loop_close": True}]
    return {"strain": strain_cfgs, "disp": disp_cfgs, "loop": loop_closed}


def cmd_prepare(args: argparse.Namespace) -> int:
    work = Path(args.work_dir)
    trajs = _load_manifest_trajectories(args.material)
    unique_cfgs: dict[str, dict[str, Any]] = {}
    for cfg_list in trajs.values():
        for c in cfg_list:
            unique_cfgs[c["id"]] = c
    for cid, c in sorted(unique_cfgs.items()):
        dest = work / "inputs" / "dft" / "group" / f"{args.material}_{cid}"
        dest.mkdir(parents=True, exist_ok=True)
        _write_poscar(Path(c["inputs"]), dest / "POSCAR", f"{args.material}_{cid}")
    print(f"[Exp-C prepare] {args.material}: wrote {len(unique_cfgs)} POSCARs under {work}/inputs/dft/group/", flush=True)
    return 0


def _load_ir_for_source(material: str, cfg: dict[str, Any], source: str, work: Path) -> TightBindingIR:
    if source == "dft":
        return DeepHAdapter.load(Path(cfg["inputs"]))
    umm_dir = work / "inputs" / "dft" / "group" / f"{material}_{cfg['id']}"
    ir = DeepHAdapter.load(umm_dir)
    info_path = umm_dir / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("fermi_energy_eV") is None:
        ef, _ = recompute_fermi_energy_from_occupation(ir, float(info["occupation"]), kmesh=(4, 4, 1))
        info["fermi_energy_eV"] = ef
        info["fermi_level"] = ef
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    ir.fermi_energy_eV = float(info["fermi_energy_eV"])
    return ir


def _run_independent_baseline(
    irs: list[TightBindingIR],
    params: list[float],
    *,
    num_wann: int,
    kmesh: tuple[int, int, int],
    win_rel: tuple[float, float],
) -> dict[str, Any]:
    k_fracs = construct_kmesh(kmesh)
    cells_ws, _, _ = compute_ws_cells(irs[0].lattice, kmesh)
    H_R_list = []
    W_k_list = []
    H_k_sp_list = []
    S_k_sp_list = []
    for ir in irs:
        ef = float(ir.fermi_energy_eV)
        red = reduce_deeph_hamiltonian(
            ir,
            num_wann=num_wann,
            kmesh=kmesh,
            target_window_eV=(ef + win_rel[0], ef + win_rel[1]),
            num_band=ir.n_ao,
            optimize_mode="joint_manifold",
            opt_iters=60,
            validate_offgrid=False,
            benchmark_speedup=False,
        )
        Hk_sp = [bloch_sparse(ir.H_R, kf, hermitian=True) for kf in k_fracs]
        Sk_sp = [bloch_sparse(ir.S_R, kf, hermitian=True) for kf in k_fracs]
        Heff_k = [0.5 * (W.conj().T @ (H @ W) + (W.conj().T @ (H @ W)).conj().T) for W, H in zip(red.W_k, Hk_sp)]
        H_R_list.append(_bloch_to_hr_blocks(Heff_k, k_fracs, cells_ws))
        W_k_list.append(red.W_k)
        H_k_sp_list.append(Hk_sp)
        S_k_sp_list.append(Sk_sp)
    cont = trajectory_continuity_metrics(H_R_list, params)
    # Check naive raw derivative commutator at center config if uniform spacing
    center_deriv = None
    mid = len(irs) // 2
    if len(irs) >= 3:
        dp_l = params[mid] - params[mid - 1]
        dp_r = params[mid + 1] - params[mid]
        if dp_l > 0 and dp_r > 0 and abs(dp_l - dp_r) / max(dp_l, dp_r) < 1e-3:
            dres = compute_covariant_parameter_derivative(
                H_k_sp_list[mid - 1], H_k_sp_list[mid], H_k_sp_list[mid + 1],
                S_k_sp_list[mid - 1], S_k_sp_list[mid], S_k_sp_list[mid + 1],
                W_k_list[mid - 1], W_k_list[mid], W_k_list[mid + 1],
                delta_lambda=0.5 * (dp_l + dp_r),
            )
            center_deriv = {
                "max_raw_dH_W_norm": float(np.max(np.abs(dres.dH_W_raw))),
                "max_gauge_drift_commutator": dres.audit["max_raw_gauge_drift_commutator"],
                "max_hf_err": dres.audit["max_hellmann_feynman_err"],
            }
    return {"continuity": cont, "center_deriv": center_deriv}


def _evaluate_gap_along_trajectory(models: list[Any]) -> dict[str, Any]:
    """Compute band gap at Gamma/K (dense 12x12x1 mesh) for each config to extract dE_g/dlambda."""
    k_dense = construct_kmesh((12, 12, 1))
    gaps = []
    vbms = []
    cbms = []
    for m in models:
        ef = float(m.fermi_energy_eV)
        evals = WannierInterpolator(m).solve_k(k_dense, return_vectors=False)
        below = evals[evals <= ef]
        above = evals[evals > ef]
        vbm = float(np.max(below)) if below.size else float("nan")
        cbm = float(np.min(above)) if above.size else float("nan")
        vbms.append(vbm)
        cbms.append(cbm)
        gaps.append(cbm - vbm)
    return {"gaps_eV": gaps, "vbm_eV": vbms, "cbm_eV": cbms}


def _evaluate_trajectory(
    material: str,
    traj_name: str,
    cfgs: list[dict[str, Any]],
    source: str,
    work: Path,
) -> dict[str, Any]:
    spec = MATERIAL_SPECS[material]
    nw = int(spec["num_wann"])
    kmesh = tuple(spec["kmesh"])
    win_rel = tuple(spec["win_rel"])

    irs = [_load_ir_for_source(material, c, source, work) for c in cfgs]
    params = [float(c["param"]) for c in cfgs]
    # Pick equilibrium (param == 0) as ref_index
    ref_idx = int(np.argmin([abs(p) for p in params]))
    ef_ref = float(irs[ref_idx].fermi_energy_eV)
    win_ref = (ef_ref + win_rel[0], ef_ref + win_rel[1])

    out: dict[str, Any] = {
        "material": material,
        "trajectory": traj_name,
        "source": source,
        "n_configs": len(irs),
        "ref_index": ref_idx,
        "num_wann": nw,
        "kmesh": list(kmesh),
    }

    # 1. Independent gauge baseline (no continuous gauge)
    t0 = time.perf_counter()
    out["independent"] = _run_independent_baseline(irs, params, num_wann=nw, kmesh=kmesh, win_rel=win_rel)
    out["independent"]["wall_seconds"] = round(time.perf_counter() - t0, 3)

    # 2. CRAC-Lowdin vs CRAC-SparseS
    for metric in ("lowdin", "sparse_s"):
        t1 = time.perf_counter()
        traj = build_continuous_gauge_trajectory(
            irs,
            params,
            num_wann=nw,
            kmesh=kmesh,
            ref_index=ref_idx,
            target_window_eV=win_ref,
            num_band=irs[0].n_ao,
            metric=metric,
            subspace_mode="ref_soft_weighted",
            compute_derivatives=(traj_name != "loop"),
        )
        elapsed = time.perf_counter() - t1

        # Extract center-point Pulay norm & detailed covariant derivative summary
        center_detail = None
        if traj_name != "loop" and len(irs) >= 3:
            mid = ref_idx if 0 < ref_idx < len(irs) - 1 else (len(irs) // 2)
            dp = 0.5 * ((params[mid] - params[mid - 1]) + (params[mid + 1] - params[mid]))
            dres = compute_covariant_parameter_derivative(
                traj.H_k_sp_list[mid - 1], traj.H_k_sp_list[mid], traj.H_k_sp_list[mid + 1],
                traj.S_k_sp_list[mid - 1], traj.S_k_sp_list[mid], traj.S_k_sp_list[mid + 1],
                traj.W_k_list[mid - 1], traj.W_k_list[mid], traj.W_k_list[mid + 1],
                delta_lambda=dp,
            )
            g_off = dres.g_cov_bloch.copy()
            for ik in range(len(traj.k_fracs)):
                np.fill_diagonal(g_off[ik], 0.0)
            center_detail = {
                "center_param": params[mid],
                "delta_lambda": dp,
                "max_raw_dH_W_norm": float(np.max(np.abs(dres.dH_W_raw))),
                "max_g_cov_norm": float(np.max(np.abs(dres.g_cov))),
                "max_pulay_norm": float(np.max(np.abs(dres.pulay_term))),
                "max_gauge_drift_commutator": dres.audit["max_raw_gauge_drift_commutator"],
                "max_hellmann_feynman_err": dres.audit["max_hellmann_feynman_err"],
                "max_ao_vs_cov_subspace_diff": dres.audit["max_ao_vs_cov_subspace_diff"],
                "max_orthonormality_deriv_residual": dres.audit["max_orthonormality_deriv_residual"],
                "offdiag_coupling_rms": float(np.sqrt(np.mean(np.abs(g_off) ** 2))),
                "offdiag_coupling_max": float(np.max(np.abs(g_off))),
                "dE_hf_gamma": dres.dE_hf[0].tolist(),
                "dE_fd_gamma": dres.dE_fd[0].tolist(),
            }

        gap_info = _evaluate_gap_along_trajectory(traj.models)
        # Central-FD gap slope at equilibrium
        gap_slope = None
        if traj_name != "loop" and 0 < ref_idx < len(irs) - 1:
            dp_g = params[ref_idx + 1] - params[ref_idx - 1]
            if abs(dp_g) > 1e-12:
                gap_slope = float((gap_info["gaps_eV"][ref_idx + 1] - gap_info["gaps_eV"][ref_idx - 1]) / dp_g)

        out[f"crac_{metric}"] = {
            "wall_seconds": round(elapsed, 3),
            "continuity": traj.continuity,
            "center_derivative": center_detail,
            "gap_eq_eV": gap_info["gaps_eV"][ref_idx],
            "gap_slope_dEg_dlambda": gap_slope,
            "gaps_eV": gap_info["gaps_eV"],
            "n_interior_derivatives": len(traj.derivatives),
        }

    # 3. Isolated valence-manifold covariant-derivative check (zero subspace leakage)
    if traj_name != "loop" and "val_nw" in spec:
        val_nw = int(spec["val_nw"])
        val_win_rel = tuple(spec["val_win_rel"])
        val_win_ref = (ef_ref + val_win_rel[0], ef_ref + val_win_rel[1])
        try:
            traj_val = build_continuous_gauge_trajectory(
                irs,
                params,
                num_wann=val_nw,
                kmesh=kmesh,
                ref_index=ref_idx,
                target_window_eV=val_win_ref,
                num_band=irs[0].n_ao,
                metric="sparse_s",
                subspace_mode="ref_direct",
                compute_derivatives=False,
            )
            mid = ref_idx if 0 < ref_idx < len(irs) - 1 else (len(irs) // 2)
            dp = 0.5 * ((params[mid] - params[mid - 1]) + (params[mid + 1] - params[mid]))
            dres_v = compute_covariant_parameter_derivative(
                traj_val.H_k_sp_list[mid - 1], traj_val.H_k_sp_list[mid], traj_val.H_k_sp_list[mid + 1],
                traj_val.S_k_sp_list[mid - 1], traj_val.S_k_sp_list[mid], traj_val.S_k_sp_list[mid + 1],
                traj_val.W_k_list[mid - 1], traj_val.W_k_list[mid], traj_val.W_k_list[mid + 1],
                delta_lambda=dp,
            )
            out["isolated_valence_covariant_check"] = {
                "num_wann": val_nw,
                "continuity": traj_val.continuity,
                "max_pulay_norm": float(np.max(np.abs(dres_v.pulay_term))),
                "max_gauge_drift_commutator": dres_v.audit["max_raw_gauge_drift_commutator"],
                "max_hellmann_feynman_err": dres_v.audit["max_hellmann_feynman_err"],
                "max_ao_vs_cov_subspace_diff": dres_v.audit["max_ao_vs_cov_subspace_diff"],
                "max_orthonormality_deriv_residual": dres_v.audit["max_orthonormality_deriv_residual"],
            }
        except Exception as exc:
            out["isolated_valence_covariant_check"] = {"error": f"{type(exc).__name__}: {exc}"}

    return out


def cmd_analyze(args: argparse.Namespace) -> int:
    work = Path(args.work_dir)
    trajs = _load_manifest_trajectories(args.material)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    traj_names = [t.strip() for t in args.trajectories.split(",") if t.strip()]

    results: list[dict[str, Any]] = []
    for tname in traj_names:
        for src in sources:
            print(f"[Exp-C analyze] {args.material} | traj={tname} | source={src}...", flush=True)
            t0 = time.perf_counter()
            row = _evaluate_trajectory(args.material, tname, trajs[tname], src, work)
            row["total_wall_seconds"] = round(time.perf_counter() - t0, 3)
            ic = row["independent"]["continuity"]
            sc = row["crac_sparse_s"]["continuity"]
            lc = row["crac_lowdin"]["continuity"]
            cd = row["crac_sparse_s"]["center_derivative"] or {}
            print(
                f"  -> Indep d1={ic['d1_max_eV']:.2f} rho={ic['smoothness_rho']:.2f} | "
                f"SparseS d1={sc['d1_max_eV']:.3f} rho={sc['smoothness_rho']:.3f} hol={sc['endpoint_diff_eV']:.2e} | "
                f"Lowdin d1={lc['d1_max_eV']:.3f} rho={lc['smoothness_rho']:.3f} | "
                f"Pulay={cd.get('max_pulay_norm')} HF_err={cd.get('max_hellmann_feynman_err')} "
                f"dEg/dl={row['crac_sparse_s']['gap_slope_dEg_dlambda']}",
                flush=True,
            )
            results.append(row)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "direction_c_continuous_gauge_dft_vs_umm",
        "material": args.material,
        "results": results,
    }
    out_p.write_text(json.dumps(json_sanitize(payload), indent=2), encoding="utf-8")
    print(f"[Exp-C] Saved summary to {out_p}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Direction C continuous-gauge + covariant derivative benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--material", required=True, choices=list(MATERIAL_SPECS))
    p_prep.add_argument("--work-dir", required=True)
    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--material", required=True, choices=list(MATERIAL_SPECS))
    p_ana.add_argument("--work-dir", required=True)
    p_ana.add_argument("--sources", default="dft,umm")
    p_ana.add_argument("--trajectories", default="strain,disp,loop")
    p_ana.add_argument("--out-json", required=True)
    args = ap.parse_args()
    if args.cmd == "prepare":
        return cmd_prepare(args)
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
