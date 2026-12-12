"""Unified CandidateGenerator and multi-fidelity SuccessiveHalvingScheduler with provenance logging."""
from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .ir import TightBindingIR
from .metrics import Evaluator, compute_orbital_character_overlap_error
from .wannier.export import write_wannier_hr
from .wannier.init import pdwf_init, scdm_init, select_pdwf_projector_sets
from .wannier.kmesh import KPoint, clamp_overlaps
from .wannier.optimize import optimize_damped_smv, optimize_joint_manifold, optimize_mlwf
from .wannier.spread import per_orbital_spreads

HOLDOUT_SHIFT = (math.sqrt(5.0) - 1.0) / 100.0
SELECTION_SHIFT = math.sqrt(2.0) / 100.0


def holdout_points(mesh: list[int] | tuple[int, int, int]) -> np.ndarray:
    """Half-grid shifted by irrational HOLDOUT_SHIFT along periodic axes (never used in search)."""
    m = [int(x) for x in mesh]
    pts = []
    for ix in range(m[0]):
        for iy in range(m[1]):
            for iz in range(m[2]):
                k = [(ix + 0.5) / m[0], (iy + 0.5) / m[1], (iz + 0.5) / m[2]]
                for ax in range(3):
                    k[ax] = (k[ax] + HOLDOUT_SHIFT) % 1.0 if m[ax] > 1 else 0.0
                pts.append(k)
    return np.asarray(pts, dtype=np.float64)


def selection_points(mesh: list[int] | tuple[int, int, int]) -> np.ndarray:
    """Independent selection grid shifted by SELECTION_SHIFT (disjoint from training and holdout)."""
    m = [min(int(x), 4) if int(x) > 1 else 1 for x in mesh]
    pts = []
    for ix in range(m[0]):
        for iy in range(m[1]):
            for iz in range(m[2]):
                k = [(ix + 0.5) / m[0], (iy + 0.5) / m[1], (iz + 0.5) / m[2]]
                for ax in range(3):
                    k[ax] = (k[ax] + SELECTION_SHIFT) % 1.0 if m[ax] > 1 else 0.0
                pts.append(k)
    return np.asarray(pts, dtype=np.float64)


def points_disjoint_from_mesh(pts: np.ndarray, mesh: list[int] | tuple[int, int, int], tol: float = 1e-9) -> bool:
    for k in pts:
        on_grid = True
        for d in range(3):
            m = int(mesh[d])
            if m <= 1:
                continue
            v = float(k[d]) * m
            if abs(v - round(v)) > tol:
                on_grid = False
                break
        if on_grid:
            return False
    return True


def recommend_sigma(target_span_eV: float) -> float:
    return float(min(6.0, max(2.0, 0.5 * float(target_span_eV))))


@dataclass
class CandidateSpec:
    candidate_id: str
    init_method: str  # "scdm" | "pdwf"
    num_wann: int
    kernel: str = "gaussian"
    sigma: float = 2.0
    basis: str = "lowdin"
    opt_mode: str = "joint_manifold"  # "none" | "mlwf" | "damped_smv" | "joint_manifold"
    spread_form: str = "log"
    projector_ids: Optional[list[int]] = None


@dataclass
class CandidateResult:
    spec: CandidateSpec
    rung: int
    budget_iters: int
    frames: list[np.ndarray]
    H_k_list: list[np.ndarray]
    selection_rms_meV: Optional[float]
    selection_unmatched: int
    selection_ghosts: int
    spread_mean: float
    spread_max: float
    omega_total: float
    omega_i: float
    omega_tilde: float
    orbital_char_err: Optional[float]
    opt_stats: dict[str, Any] = field(default_factory=dict)

    def rank_key(self) -> tuple[int, float, float, int]:
        rms = self.selection_rms_meV if self.selection_rms_meV is not None else 1e12
        return (
            self.selection_unmatched + self.selection_ghosts,
            rms,
            self.spread_mean,
            self.spec.num_wann,
        )

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.spec.candidate_id,
            "rung": self.rung,
            "budget_iters": self.budget_iters,
            "spec": asdict(self.spec),
            "selection_rms_meV": self.selection_rms_meV,
            "selection_unmatched": self.selection_unmatched,
            "selection_ghosts": self.selection_ghosts,
            "spread_mean": self.spread_mean,
            "spread_max": self.spread_max,
            "omega_total": self.omega_total,
            "omega_i": self.omega_i,
            "omega_tilde": self.omega_tilde,
            "orbital_char_err": self.orbital_char_err,
            "opt_stats": self.opt_stats,
        }


class CandidateGenerator:
    """Generate a structured, non-cascading candidate space across SCDM and PDWF initializers."""

    def generate(
        self,
        ir: TightBindingIR,
        E_list: list[np.ndarray],
        C_list: list[np.ndarray],
        S_list: list[np.ndarray],
        target_ids: list[list[int]],
        *,
        nb: int,
        spinful: bool,
        target_span_eV: float,
        explicit_nw: Optional[int] = None,
        explicit_nw_candidates: Optional[list[int]] = None,
        scdm_kernel: str = "gaussian",
        scdm_sigma: float = 2.0,
        scdm_basis: str = "lowdin",
        opt_mode: str = "joint_manifold",
        has_manual_kernel: bool = False,
        has_manual_sigma: bool = False,
    ) -> list[CandidateSpec]:
        nf_max = max((len(t) for t in target_ids), default=1)
        min_nw = max(1, nf_max)
        if spinful and min_nw % 2 == 1:
            min_nw = min(nb, min_nw + 1)

        if explicit_nw is not None:
            nw_list = [explicit_nw]
        elif explicit_nw_candidates is not None:
            nw_list = [w for w in explicit_nw_candidates if min_nw <= w <= nb]
            if not nw_list:
                nw_list = [min(nb, max(min_nw, explicit_nw_candidates[0]))]
        else:
            raw = [min_nw]
            if min_nw < nb:
                for cand in (min_nw + 2, min(nb, 2 * nf_max), min(nb, 3 * nf_max)):
                    if min_nw <= cand <= nb:
                        raw.append(cand)
            if spinful:
                raw = [w if w % 2 == 0 else min(nb, w + 1) for w in raw]
            nw_list = sorted(set(w for w in raw if min_nw <= w <= nb))[:4]

        kernels = [scdm_kernel] if has_manual_kernel else list(dict.fromkeys([scdm_kernel, "erfc" if scdm_kernel == "gaussian" else "gaussian"]))
        rec_sig = recommend_sigma(target_span_eV)
        sigmas = [scdm_sigma] if has_manual_sigma else list(dict.fromkeys([scdm_sigma, rec_sig]))

        specs: list[CandidateSpec] = []
        cid = 0
        for nw in nw_list:
            for kern in kernels:
                for sig in sigmas:
                    cid += 1
                    eff_mode = "mlwf" if nw == nb else opt_mode
                    specs.append(
                        CandidateSpec(
                            candidate_id=f"cand_{cid:02d}_scdm_{kern}_nw{nw}",
                            init_method="scdm",
                            num_wann=nw,
                            kernel=kern,
                            sigma=sig,
                            basis=scdm_basis,
                            opt_mode=eff_mode,
                            spread_form="log" if eff_mode == "joint_manifold" else "standard",
                        )
                    )
                    if len(specs) >= 6:
                        break
                if len(specs) >= 6:
                    break

        # Add complete-shell PDWF candidates when atomic shells match
        if ir.shells and explicit_nw is None:
            pdwf_sets = select_pdwf_projector_sets(
                ir.shells,
                E_list,
                C_list,
                S_list,
                target_ids,
                min_nw=min_nw,
                max_nw=nb,
                max_sets=2,
            )
            for pset in pdwf_sets:
                cid += 1
                nw_p = len(pset)
                eff_mode = "mlwf" if nw_p == nb else opt_mode
                specs.append(
                    CandidateSpec(
                        candidate_id=f"cand_{cid:02d}_pdwf_nw{nw_p}",
                        init_method="pdwf",
                        num_wann=nw_p,
                        opt_mode=eff_mode,
                        spread_form="log" if eff_mode == "joint_manifold" else "standard",
                        projector_ids=pset,
                    )
                )
        return specs


class SuccessiveHalvingScheduler:
    """Multi-fidelity tournament over CandidateSpec using selection-set evaluation and search_log.jsonl."""

    def __init__(
        self,
        *,
        eta: int = 2,
        rung0_iters: int = 30,
        rung1_iters: int = 250,
        optimizer: str = "cg",
    ) -> None:
        self.eta = max(2, int(eta))
        self.rung0_iters = int(rung0_iters)
        self.rung1_iters = int(rung1_iters)
        self.optimizer = optimizer

    def _run_candidate(
        self,
        spec: CandidateSpec,
        rung: int,
        budget_iters: int,
        *,
        ir: TightBindingIR,
        ks: np.ndarray,
        mesh: list[int],
        E_list: list[np.ndarray],
        C_list: list[np.ndarray],
        S_list: list[np.ndarray],
        kpoints: list[KPoint],
        frozen_ids: list[list[int]],
        target_ids: list[list[int]],
        eff_ef: float,
        sel_points: np.ndarray,
        sel_ref_targets: list[list[float]],
        sel_window: Optional[tuple[float, float]],
        sel_evaluator: Evaluator,
        warm_frames: Optional[list[np.ndarray]] = None,
    ) -> CandidateResult:
        nb = E_list[0].shape[0]
        nw = spec.num_wann
        eff_frozen = [f[:nw] if len(f) > nw else f for f in frozen_ids]

        if warm_frames is not None:
            U_init = [u.copy() for u in warm_frames]
            cur_frozen = eff_frozen
        elif spec.init_method == "pdwf" and spec.projector_ids is not None:
            U_init, cur_frozen, _, _ = pdwf_init(
                E_list,
                C_list,
                S_list,
                spec.projector_ids,
                mandatory_frozen_ids=eff_frozen,
            )
        else:
            U_init, _ = scdm_init(
                E_list,
                C_list,
                S_list,
                nw,
                kernel=spec.kernel,
                mu=eff_ef,
                sigma=spec.sigma,
                basis=spec.basis,
                frozen_ids=eff_frozen,
                fermi=eff_ef,
            )
            cur_frozen = eff_frozen

        if spec.opt_mode == "none" or budget_iters <= 0:
            frames = U_init
            opt_stats: dict[str, Any] = {"mode": "none", "iterations": 0, "converged": True}
        elif nw == nb or spec.opt_mode == "mlwf":
            frames, opt_stats = optimize_mlwf(
                kpoints,
                U_init,
                optimizer=self.optimizer,
                spread_form=spec.spread_form,
                iterations=budget_iters,
            )
        elif spec.opt_mode == "damped_smv":
            frames, opt_stats = optimize_damped_smv(
                kpoints,
                U_init,
                cur_frozen,
                target_ids,
                energies=E_list,
                iterations=budget_iters,
            )
        else:
            frames, opt_stats = optimize_joint_manifold(
                kpoints,
                U_init,
                cur_frozen,
                target_ids,
                energies=E_list,
                spread_form=spec.spread_form,
                iterations=budget_iters,
                optimizer=self.optimizer,
            )

        H_k_list = [
            0.5 * (frames[k].conj().T @ np.diag(E_list[k]) @ frames[k] + (frames[k].conj().T @ np.diag(E_list[k]) @ frames[k]).conj().T)
            for k in range(len(E_list))
        ]
        U_arr = np.stack(frames, axis=2)
        om_tot, om_i, om_tilde, _, omega_n = per_orbital_spreads(kpoints, U_arr, spread_form="standard")
        sp_mean = float(np.mean(omega_n)) if len(omega_n) else 0.0
        sp_max = float(np.max(omega_n)) if len(omega_n) else 0.0

        C_dft_target = [C_list[k][:, target_ids[k]] for k in range(len(C_list))]
        W_wann = [C_list[k] @ frames[k] for k in range(len(C_list))]
        orb_err = compute_orbital_character_overlap_error(C_dft_target, W_wann, S_list)

        with tempfile.TemporaryDirectory() as tmp:
            hr_tmp = Path(tmp) / "cand_hr.dat"
            write_wannier_hr(hr_tmp, H_k_list, ks, mesh, lattice_cols=ir.lattice)
            sel_metrics = sel_evaluator.evaluate(
                points=sel_points,
                ref_targets=sel_ref_targets,
                hr_path=hr_tmp,
                lattice_rows=ir.lattice_rows,
                true_ef=eff_ef,
                window=sel_window,
                evaluation_set="selection",
            )

        return CandidateResult(
            spec=spec,
            rung=rung,
            budget_iters=budget_iters,
            frames=frames,
            H_k_list=H_k_list,
            selection_rms_meV=sel_metrics["target_rms_meV"],
            selection_unmatched=int(sel_metrics["unmatched_targets"]),
            selection_ghosts=int(sel_metrics["ghosts_total"]),
            spread_mean=sp_mean,
            spread_max=sp_max,
            omega_total=om_tot,
            omega_i=om_i,
            omega_tilde=om_tilde,
            orbital_char_err=orb_err,
            opt_stats=opt_stats,
        )

    def run(
        self,
        specs: list[CandidateSpec],
        *,
        ir: TightBindingIR,
        ks: np.ndarray,
        mesh: list[int],
        E_list: list[np.ndarray],
        C_list: list[np.ndarray],
        S_list: list[np.ndarray],
        kpoints: list[KPoint],
        frozen_ids: list[list[int]],
        target_ids: list[list[int]],
        eff_ef: float,
        sel_points: np.ndarray,
        sel_ref_targets: list[list[float]],
        sel_window: Optional[tuple[float, float]],
        sel_evaluator: Evaluator,
        log_path: Optional[Path] = None,
    ) -> tuple[CandidateResult, list[CandidateResult]]:
        kpts_clamped, _, _ = clamp_overlaps(kpoints, apply=True)
        all_records: list[CandidateResult] = []

        # Rung 0: coarse budget screening across all candidates
        rung0_results: list[CandidateResult] = []
        for spec in specs:
            res = self._run_candidate(
                spec,
                rung=0,
                budget_iters=self.rung0_iters,
                ir=ir,
                ks=ks,
                mesh=mesh,
                E_list=E_list,
                C_list=C_list,
                S_list=S_list,
                kpoints=kpts_clamped,
                frozen_ids=frozen_ids,
                target_ids=target_ids,
                eff_ef=eff_ef,
                sel_points=sel_points,
                sel_ref_targets=sel_ref_targets,
                sel_window=sel_window,
                sel_evaluator=sel_evaluator,
            )
            rung0_results.append(res)
            all_records.append(res)

        rung0_results.sort(key=lambda r: r.rank_key())
        n_promote = max(1, math.ceil(len(rung0_results) / self.eta))
        promoted = rung0_results[:n_promote]

        # Rung 1: full-budget refinement on promoted candidates (warm-started from Rung 0)
        rung1_results: list[CandidateResult] = []
        for prev in promoted:
            res1 = self._run_candidate(
                prev.spec,
                rung=1,
                budget_iters=self.rung1_iters,
                ir=ir,
                ks=ks,
                mesh=mesh,
                E_list=E_list,
                C_list=C_list,
                S_list=S_list,
                kpoints=kpts_clamped,
                frozen_ids=frozen_ids,
                target_ids=target_ids,
                eff_ef=eff_ef,
                sel_points=sel_points,
                sel_ref_targets=sel_ref_targets,
                sel_window=sel_window,
                sel_evaluator=sel_evaluator,
                warm_frames=prev.frames,
            )
            rung1_results.append(res1)
            all_records.append(res1)

        rung1_results.sort(key=lambda r: r.rank_key())
        winner = rung1_results[0]

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as fh:
                for rec in all_records:
                    fh.write(json.dumps(rec.to_log_dict()) + "\n")

        return winner, all_records
