"""Unified CandidateGenerator and multi-fidelity SuccessiveHalvingScheduler with provenance logging."""
from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .ir import AWError, ERR_RUNTIME, EvaluationConfig, TightBindingIR
from .metrics import Evaluator, compute_orbital_character_overlap_error
from .wannier.export import eval_hr_bloch, write_wannier_hr
from .wannier.init import detect_isolated_manifold, pdwf_init, scdm_init, select_pdwf_projector_sets
from .wannier.kmesh import KPoint, Neighbor, clamp_overlaps
from .wannier.optimize import optimize_damped_smv, optimize_joint_manifold, optimize_mlwf
from .wannier.spread import per_orbital_spreads

HOLDOUT_SHIFT = (math.sqrt(5.0) - 1.0) / 100.0
SELECTION_SHIFT = math.sqrt(2.0) / 100.0


def build_evaluation_scope(
    points: np.ndarray,
    ref_targets: list[list[float]],
    *,
    ef: float,
    true_ef: float,
    window: Optional[tuple[float, float]],
    hw: Optional[float],
    eval_cfg: EvaluationConfig,
) -> dict[str, Any]:
    """Deterministic scope fingerprint guaranteeing identical apples-to-apples candidate ranking."""
    return {
        "points": [[round(float(x), 10) for x in p] for p in np.asarray(points, dtype=np.float64)],
        "window": [round(float(window[0]), 10), round(float(window[1]), 10)] if window is not None else None,
        "ef": round(float(ef), 10),
        "true_ef": round(float(true_ef), 10),
        "hw": round(float(hw), 10) if hw is not None else None,
        "evaluation": asdict(eval_cfg),
        "target_counts": [len(row) for row in ref_targets],
    }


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
    n_active = sum(1 for x in mesh if int(x) > 1)
    cap = 8 if n_active <= 1 else (6 if n_active == 2 else 4)
    m = [min(int(x), cap) if int(x) > 1 else 1 for x in mesh]
    pts = []
    for ix in range(m[0]):
        for iy in range(m[1]):
            for iz in range(m[2]):
                k = [(ix + 0.5) / m[0], (iy + 0.5) / m[1], (iz + 0.5) / m[2]]
                for ax in range(3):
                    k[ax] = (k[ax] + SELECTION_SHIFT) % 1.0 if m[ax] > 1 else 0.0
                pts.append(k)
    return np.asarray(pts, dtype=np.float64)


def _trim_kpoints(mesh: list[int] | tuple[int, int, int]) -> np.ndarray:
    """Return all 2^d TRIM k-points along periodic mesh axes."""
    axes = [[0.0, 0.5] if int(m) > 1 else [0.0] for m in mesh]
    return np.asarray([[kx, ky, kz] for kx in axes[0] for ky in axes[1] for kz in axes[2]], dtype=np.float64)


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
    opt_mode: str = "joint_manifold"  # "none" | "mlwf" | "isolated_mlwf" | "damped_smv" | "joint_manifold"
    spread_form: str = "log"
    hamiltonian_weight: float = 0.0
    projector_ids: Optional[list[int]] = None
    band_range: Optional[tuple[int, int]] = None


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
    selection_metrics: dict[str, Any] = field(default_factory=dict)
    selection_kramers_meV: Optional[float] = None

    def _is_stalled_exploded(self) -> bool:
        stalled = self.opt_stats.get("stop_reason") == "linesearch_stalled" and int(self.opt_stats.get("iterations", 0)) <= 2
        return (not np.isfinite(self.spread_mean)) or (stalled and self.spread_mean > 30.0) or (self.spread_mean > 80.0)

    def _trs_ok(self, trs_enforce: bool, kramers_tol_meV: float) -> bool:
        if not trs_enforce or self.selection_kramers_meV is None:
            return True
        return float(self.selection_kramers_meV) <= float(kramers_tol_meV)

    def rank_key(
        self,
        tolerance_meV: float = 5.0,
        max_ghost_states: int = 0,
        *,
        trs_enforce: bool = False,
        kramers_tol_meV: float = 2.0,
    ) -> tuple[int, float, float, float, int]:
        rms = self.selection_rms_meV
        sp = float(self.spread_mean) if np.isfinite(self.spread_mean) else 1e12
        if self.selection_unmatched > 0 or rms is None or not np.isfinite(rms):
            return (2, float(self.selection_unmatched), float(self.selection_ghosts), sp, int(self.spec.num_wann))
        trs_ok = self._trs_ok(trs_enforce, kramers_tol_meV)
        if (
            self.selection_ghosts <= max_ghost_states
            and rms <= tolerance_meV
            and trs_ok
            and not self._is_stalled_exploded()
        ):
            return (0, float(rms), float(rms), sp, int(self.spec.num_wann))
        excess_ghosts = max(0, self.selection_ghosts - max_ghost_states)
        spread_pen = 5.0 * max(0.0, sp - 30.0)
        stall_pen = 500.0 if self._is_stalled_exploded() else 0.0
        trs_pen = (
            2.0 * max(0.0, float(self.selection_kramers_meV) - float(kramers_tol_meV))
            if (trs_enforce and not trs_ok and self.selection_kramers_meV is not None)
            else 0.0
        )
        composite = float(rms) + 15.0 * float(excess_ghosts) + spread_pen + stall_pen + trs_pen
        return (1, composite, float(rms), sp, int(self.spec.num_wann))

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.spec.candidate_id,
            "rung": self.rung,
            "budget_iters": self.budget_iters,
            "spec": asdict(self.spec),
            "selection_rms_meV": self.selection_rms_meV,
            "selection_unmatched": self.selection_unmatched,
            "selection_ghosts": self.selection_ghosts,
            "selection_kramers_meV": self.selection_kramers_meV,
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
        hamiltonian_weight: float = 0.05,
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
        sigmas = [scdm_sigma] if has_manual_sigma else list(dict.fromkeys([rec_sig, scdm_sigma]))

        # Discover complete-shell PDWF sets first so isolated_mlwf can pair with matching shells
        pdwf_sets: list[list[int]] = []
        if ir.shells and explicit_nw is None:
            pdwf_sets = select_pdwf_projector_sets(
                ir.shells,
                E_list,
                C_list,
                S_list,
                target_ids,
                min_nw=min_nw,
                max_nw=nb,
                max_sets=3,
            )

        specs: list[CandidateSpec] = []
        cid = 0

        # Place direct-gap isolated composite manifold MLWF candidates FIRST so fast-path early-stop
        # can immediately confirm zero-ghost exact-manifold models without wasting minutes on disentanglement.
        max_iso_nw = min(nb - 1, max(32, 4 * nf_max))
        iso_range = detect_isolated_manifold(E_list, target_ids, min_direct_gap_eV=0.25, max_nw=max_iso_nw)
        if iso_range is not None:
            nw_iso = iso_range[1] - iso_range[0] + 1
            if explicit_nw is None or explicit_nw == nw_iso:
                cid += 1
                specs.append(
                    CandidateSpec(
                        candidate_id=f"cand_{cid:02d}_iso_scdm_nw{nw_iso}",
                        init_method="scdm",
                        num_wann=nw_iso,
                        kernel="isolated",
                        sigma=scdm_sigma,
                        basis=scdm_basis,
                        opt_mode="isolated_mlwf",
                        spread_form="log",
                        band_range=iso_range,
                    )
                )
                matching_pdwf = next((ps for ps in pdwf_sets if len(ps) == nw_iso), None)
                if matching_pdwf is not None:
                    cid += 1
                    specs.append(
                        CandidateSpec(
                            candidate_id=f"cand_{cid:02d}_iso_pdwf_nw{nw_iso}",
                            init_method="pdwf",
                            num_wann=nw_iso,
                            opt_mode="isolated_mlwf",
                            spread_form="log",
                            projector_ids=matching_pdwf,
                            band_range=iso_range,
                        )
                    )

        # Spread SCDM disentanglement candidates evenly across all nw_list values
        scdm_count = 0
        for sig in sigmas:
            for nw in nw_list:
                for kern in kernels:
                    cid += 1
                    scdm_count += 1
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
                            hamiltonian_weight=float(hamiltonian_weight) if eff_mode == "joint_manifold" else 0.0,
                        )
                    )
                    if scdm_count >= 8:
                        break
                if scdm_count >= 8:
                    break
            if scdm_count >= 8:
                break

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
                    hamiltonian_weight=float(hamiltonian_weight) if eff_mode == "joint_manifold" else 0.0,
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
        active_ids: Optional[list[list[int]]] = None,
        eff_ef: float,
        sel_points: np.ndarray,
        sel_ref_targets: list[list[float]],
        sel_ref_full: Optional[list[list[float]]] = None,
        sel_window: Optional[tuple[float, float]],
        sel_evaluator: Evaluator,
        hamiltonian_scale_eV: float = 1.0,
        trs_enforce: bool = False,
        warm_frames: Optional[list[np.ndarray]] = None,
    ) -> CandidateResult:
        nb = E_list[0].shape[0]
        nw = spec.num_wann
        eff_frozen = [f[:nw] if len(f) > nw else f for f in frozen_ids]

        if spec.opt_mode == "isolated_mlwf" and spec.band_range is not None:
            b_lo, b_hi = spec.band_range
            nw_iso = b_hi - b_lo + 1
            E_sub = [e[b_lo : b_hi + 1] for e in E_list]
            C_sub = [c[:, b_lo : b_hi + 1] for c in C_list]
            kpts_sub = [
                KPoint(
                    k_index=kp.k_index,
                    neighbors=[
                        Neighbor(
                            k_index=nb_item.k_index,
                            b_vector=nb_item.b_vector.copy(),
                            weight=nb_item.weight,
                            overlap=nb_item.overlap[b_lo : b_hi + 1, b_lo : b_hi + 1].copy(),
                        )
                        for nb_item in kp.neighbors
                    ],
                )
                for kp in kpoints
            ]
            kpts_sub_c, _, _ = clamp_overlaps(kpts_sub, apply=True)
            if warm_frames is not None:
                U_sub_init = [u[b_lo : b_hi + 1, :].copy() for u in warm_frames]
            elif spec.init_method == "pdwf" and spec.projector_ids is not None:
                import scipy.linalg as la

                ids = spec.projector_ids
                U_sub_init = []
                for k_idx in range(len(E_sub)):
                    Sk = S_list[k_idx]
                    X = (Sk @ C_sub[k_idx])[ids, :]
                    S_II = 0.5 * (Sk[np.ix_(ids, ids)] + Sk[np.ix_(ids, ids)].conj().T)
                    vals, vecs = la.eigh(S_II)
                    isq = vecs @ ((1.0 / np.sqrt(np.maximum(vals, 1e-12)))[:, None] * vecs.conj().T)
                    A_sub = (isq @ X).conj().T  # (nw_iso, nw_iso)
                    u_p, _, vh_p = la.svd(A_sub, full_matrices=True)
                    U_sub_init.append(u_p @ vh_p)
            else:
                U_sub_init, _ = scdm_init(
                    E_sub,
                    C_sub,
                    S_list,
                    nw_iso,
                    kernel="isolated",
                    mu=eff_ef,
                    sigma=spec.sigma,
                    basis=spec.basis,
                )
            if budget_iters <= 0:
                U_sub_opt = U_sub_init
                opt_stats = {"mode": "isolated_mlwf", "iterations": 0, "converged": True}
            else:
                U_sub_opt, opt_stats = optimize_mlwf(
                    kpts_sub_c,
                    U_sub_init,
                    optimizer=self.optimizer,
                    spread_form=spec.spread_form,
                    iterations=budget_iters,
                )
                opt_stats["mode"] = "isolated_mlwf"
            frames = []
            for k_idx in range(len(E_list)):
                Uk = np.zeros((nb, nw_iso), dtype=np.complex128)
                Uk[b_lo : b_hi + 1, :] = U_sub_opt[k_idx]
                frames.append(Uk)
            spread_kpts = kpts_sub_c
            spread_U_arr = np.stack(U_sub_opt, axis=2)
        else:
            if warm_frames is not None:
                U_init = [u.copy() for u in warm_frames]
                cur_frozen = eff_frozen
            elif spec.init_method == "pdwf" and spec.projector_ids is not None:
                U_init, _, _, _ = pdwf_init(
                    E_list,
                    C_list,
                    S_list,
                    spec.projector_ids,
                    mandatory_frozen_ids=eff_frozen,
                    active_ids=active_ids,
                )
                # Keep only mandatory target states frozen during optimization so outer states can freely localize
                cur_frozen = eff_frozen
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
                    active_ids=active_ids,
                    fermi=eff_ef,
                )
                cur_frozen = eff_frozen

            if spec.opt_mode == "none" or budget_iters <= 0:
                frames = U_init
                opt_stats = {"mode": "none", "iterations": 0, "converged": True}
            elif nw == nb or spec.opt_mode == "mlwf":
                kpts_mlwf, _, _ = clamp_overlaps(kpoints, apply=True)
                frames, opt_stats = optimize_mlwf(
                    kpts_mlwf,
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
                    active_ids=active_ids,
                    outer_pad_eV=15.0,
                    iterations=budget_iters,
                )
            else:
                frames, opt_stats = optimize_joint_manifold(
                    kpoints,
                    U_init,
                    cur_frozen,
                    target_ids,
                    energies=E_list,
                    active_ids=active_ids,
                    outer_pad_eV=15.0,
                    spread_form=spec.spread_form,
                    hamiltonian_weight=spec.hamiltonian_weight,
                    hamiltonian_scale_eV=hamiltonian_scale_eV,
                    iterations=budget_iters,
                    optimizer=self.optimizer,
                )
            spread_kpts = kpoints
            spread_U_arr = np.stack(frames, axis=2)

        H_k_list = [
            0.5 * (frames[k].conj().T @ np.diag(E_list[k]) @ frames[k] + (frames[k].conj().T @ np.diag(E_list[k]) @ frames[k]).conj().T)
            for k in range(len(E_list))
        ]
        om_tot, om_i, om_tilde, _, omega_n = per_orbital_spreads(spread_kpts, spread_U_arr, spread_form="standard")
        sp_mean = float(np.mean(omega_n)) if len(omega_n) else 0.0
        sp_max = float(np.max(omega_n)) if len(omega_n) else 0.0

        C_dft_target = [C_list[k][:, target_ids[k]] for k in range(len(C_list))]
        W_wann = [C_list[k] @ frames[k] for k in range(len(C_list))]
        orb_err = compute_orbital_character_overlap_error(C_dft_target, W_wann, S_list)

        kramers_meV: Optional[float] = None
        with tempfile.TemporaryDirectory() as tmp:
            hr_tmp = Path(tmp) / "cand_hr.dat"
            cells_c, degs_c, H_R_c = write_wannier_hr(hr_tmp, H_k_list, ks, mesh, lattice_cols=ir.lattice)
            if trs_enforce and nw >= 2 and nw % 2 == 0:
                trims = _trim_kpoints(mesh)
                e_trims = eval_hr_bloch(
                    np.asarray(cells_c, dtype=int),
                    np.asarray(degs_c, dtype=np.float64),
                    H_R_c,
                    trims,
                )
                kramers_meV = float(np.max(np.abs(e_trims[:, 1::2] - e_trims[:, 0::2])) * 1000.0)
            sel_metrics = sel_evaluator.evaluate(
                points=sel_points,
                ref_targets=sel_ref_targets,
                hr_path=hr_tmp,
                lattice_rows=ir.lattice_rows,
                true_ef=eff_ef,
                window=sel_window,
                ref_full=sel_ref_full,
                evaluation_set="selection",
                spread_stats={
                    "spread_mean": sp_mean,
                    "spread_max": sp_max,
                    "omega_total": om_tot,
                    "omega_i": om_i,
                    "omega_tilde": om_tilde,
                },
                orbital_char_err=orb_err,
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
            selection_metrics=sel_metrics,
            selection_kramers_meV=kramers_meV,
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
        active_ids: Optional[list[list[int]]] = None,
        eff_ef: float,
        true_ef: Optional[float] = None,
        sel_points: np.ndarray,
        sel_ref_targets: list[list[float]],
        sel_ref_full: Optional[list[list[float]]] = None,
        sel_window: Optional[tuple[float, float]],
        sel_hw: Optional[float] = None,
        sel_evaluator: Evaluator,
        tolerance_meV: float = 5.0,
        max_ghost_states: int = 0,
        hamiltonian_scale_eV: float = 1.0,
        trs_enforce: bool = False,
        kramers_tol_meV: float = 2.0,
        early_stop: bool = True,
        log_path: Optional[Path] = None,
    ) -> tuple[CandidateResult, list[CandidateResult]]:
        # IMPORTANT: Do NOT run full-AO clamp_overlaps(kpoints, apply=True) before contraction!
        # Clamping the uncontracted full-AO matrix (which contains ill-conditioned high-energy virtual bands
        # with sigma_max >> 1) corrupts the physical valence/conduction sub-block. Contraction and isolated
        # sub-manifold slicing clamp only the clean physical active block.
        all_records: list[CandidateResult] = []
        eff_true_ef = eff_ef if true_ef is None else float(true_ef)
        pinned_scope = build_evaluation_scope(
            sel_points,
            sel_ref_targets,
            ef=eff_ef,
            true_ef=eff_true_ef,
            window=sel_window,
            hw=sel_hw,
            eval_cfg=sel_evaluator.cfg,
        )

        def _rank(r: CandidateResult):
            return r.rank_key(
                tolerance_meV,
                max_ghost_states,
                trs_enforce=trs_enforce,
                kramers_tol_meV=kramers_tol_meV,
            )

        def _strong_pass(r: CandidateResult) -> bool:
            rk = _rank(r)
            margin_rms = min(0.5 * float(tolerance_meV), max(0.25, 0.5 * float(tolerance_meV)))
            return (
                rk[0] == 0
                and r.selection_rms_meV is not None
                and r.selection_rms_meV <= margin_rms
                and r.spread_mean < 15.0
            )

        def _check_scope() -> None:
            cur_scope = build_evaluation_scope(
                sel_points,
                sel_ref_targets,
                ef=eff_ef,
                true_ef=eff_true_ef,
                window=sel_window,
                hw=sel_hw,
                eval_cfg=sel_evaluator.cfg,
            )
            if cur_scope != pinned_scope:
                raise AWError(ERR_RUNTIME, "Candidate search attempted to mutate selection evaluation scope")

        def _run_one(spec: CandidateSpec, rung: int, iters: int, warm: Optional[list[np.ndarray]] = None) -> CandidateResult:
            _check_scope()
            res = self._run_candidate(
                spec,
                rung=rung,
                budget_iters=iters,
                ir=ir,
                ks=ks,
                mesh=mesh,
                E_list=E_list,
                C_list=C_list,
                S_list=S_list,
                kpoints=kpoints,
                frozen_ids=frozen_ids,
                target_ids=target_ids,
                active_ids=active_ids,
                eff_ef=eff_ef,
                sel_points=sel_points,
                sel_ref_targets=sel_ref_targets,
                sel_ref_full=sel_ref_full,
                sel_window=sel_window,
                sel_evaluator=sel_evaluator,
                hamiltonian_scale_eV=hamiltonian_scale_eV,
                trs_enforce=trs_enforce,
                warm_frames=warm,
            )
            all_records.append(res)
            return res

        def _write_log() -> None:
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("w", encoding="utf-8") as fh:
                    for rec in all_records:
                        fh.write(json.dumps(rec.to_log_dict()) + "\n")

        # Level A fast-path: evaluate isolated_mlwf candidates first; if an exact zero-ghost isolated
        # composite manifold already passes with strict margin after Rung 1, return immediately without
        # spending minutes on slower disentanglement candidates.
        iso_specs = [s for s in specs if s.opt_mode == "isolated_mlwf"]
        other_specs = [s for s in specs if s.opt_mode != "isolated_mlwf"]
        rung0_results: list[CandidateResult] = []
        pre_rung1: dict[str, CandidateResult] = {}

        if iso_specs:
            iso_r0 = [_run_one(s, 0, self.rung0_iters) for s in iso_specs]
            rung0_results.extend(iso_r0)
            iso_r0_sorted = sorted(iso_r0, key=_rank)
            best_iso0 = iso_r0_sorted[0]
            if (
                early_stop
                and best_iso0.selection_unmatched == 0
                and best_iso0.selection_ghosts <= max_ghost_states
                and best_iso0._trs_ok(trs_enforce, kramers_tol_meV)
                and best_iso0.selection_rms_meV is not None
                and best_iso0.selection_rms_meV <= max(2.0 * float(tolerance_meV), 5.0)
                and best_iso0.spread_mean < 15.0
            ):
                iso_r1 = _run_one(best_iso0.spec, 1, self.rung1_iters, warm=best_iso0.frames)
                pre_rung1[best_iso0.spec.candidate_id] = iso_r1
                if _strong_pass(iso_r1):
                    _write_log()
                    return iso_r1, all_records

        # Remaining Rung 0 candidates
        for spec in other_specs:
            rung0_results.append(_run_one(spec, 0, self.rung0_iters))

        n_promote = max(1, math.ceil(len(rung0_results) / self.eta))
        by_rank = sorted(rung0_results, key=_rank)
        by_rms = sorted(
            rung0_results,
            key=lambda r: (
                1 if (r.selection_unmatched > 0 or r.selection_rms_meV is None) else 0,
                1 if r._is_stalled_exploded() else 0,
                0 if r._trs_ok(trs_enforce, kramers_tol_meV) else 1,
                r.selection_rms_meV if r.selection_rms_meV is not None else 1e12,
                r.spread_mean,
            ),
        )
        promoted: list[CandidateResult] = []
        seen_ids: set[str] = set()
        n_rank_quota = max(1, math.ceil(n_promote / 2))
        for r in by_rank[:n_rank_quota]:
            if r.spec.candidate_id not in seen_ids:
                promoted.append(r)
                seen_ids.add(r.spec.candidate_id)
        for r in by_rms:
            if len(promoted) >= n_promote:
                break
            if r.spec.candidate_id not in seen_ids:
                promoted.append(r)
                seen_ids.add(r.spec.candidate_id)
        for r in by_rank:
            if len(promoted) >= n_promote:
                break
            if r.spec.candidate_id not in seen_ids:
                promoted.append(r)
                seen_ids.add(r.spec.candidate_id)
        # Always refine strongest promoted candidates first so Level B early-stop triggers promptly
        promoted.sort(key=_rank)

        # Rung 1: full-budget refinement on promoted candidates (warm-started from Rung 0)
        rung1_results: list[CandidateResult] = []
        for idx_p, prev in enumerate(promoted):
            if prev.spec.candidate_id in pre_rung1:
                res1 = pre_rung1[prev.spec.candidate_id]
            else:
                res1 = _run_one(prev.spec, 1, self.rung1_iters, warm=prev.frames)
            rung1_results.append(res1)
            # Level B early-stop: after refining at least the top 2 promoted candidates,
            # stop early if our leading model already passes with strong margin & TRS integrity.
            if early_stop and (idx_p + 1) >= 2:
                best_so_far = min(rung1_results, key=_rank)
                if _strong_pass(best_so_far):
                    break

        rung1_results.sort(key=_rank)
        winner = rung1_results[0]
        _write_log()
        return winner, all_records
