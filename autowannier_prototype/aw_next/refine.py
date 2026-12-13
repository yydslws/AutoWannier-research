"""Property-aware target selection, error-decomposition feedback loop, multi-term objective, and outer refinement controller."""
from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .adapters.deeph import DeepHAdapter, detect_spin_mode, load_exact_overlaps_h5
from .backends.eigensolver import resolve_backend
from .constants import KB_EV_PER_K
from .interpolation import WannierInterpolator, generate_high_symmetry_kpath, generate_trims
from .ir import (
    AWError,
    ERR_INPUT_INVALID,
    EvaluationConfig,
    SpinMode,
    TightBindingIR,
)
from .metrics import Evaluator, match_states
from .model import WannierModel
from .operators import build_ao_spin_operators, project_ao_operator_to_wannier
from .pipeline import _solve_k_grid, recommend_kmesh
from .properties import get_default_registry
from .properties.registry import json_sanitize
from .search import (
    CandidateGenerator,
    CandidateResult,
    CandidateSpec,
    SuccessiveHalvingScheduler,
    holdout_points,
    selection_points,
)
from .status import PropertyStatus, aggregate_status
from .wannier.export import (
    compute_ws_cells,
    write_centres_xyz,
    write_wannier_hr,
    write_wannier_spn,
    write_wannier_tb,
)
from .wannier.init import detect_semicore_exclusion
from .wannier.kmesh import build_kpoints, construct_kmesh, midpoint_overlap

TARGET_PROPERTY_ALIASES: dict[str, str] = {
    "bands": "bands",
    "band": "bands",
    "effective_mass": "effective_mass",
    "mass": "effective_mass",
    "dos": "dos",
    "pdos": "dos",
    "boltzmann_crta": "boltzmann_crta",
    "transport": "boltzmann_crta",
    "boltzmann": "boltzmann_crta",
    "ahc": "ahc",
    "berry": "ahc",
    "berry_curvature": "ahc",
    "chern": "chern",
    "z2": "z2",
    "spin_hall": "spin_hall",
    "shc": "spin_hall",
    "spin_berry_and_shc": "spin_hall",
    "linear_optics": "linear_optics",
    "optics": "linear_optics",
    "shift_current": "shift_current",
    "flat_band": "flat_band",
    "flat_band_analysis": "flat_band",
    "moire": "flat_band",
    "quantum_metric": "quantum_metric",
    "quantum_geometry": "quantum_metric",
    "qgt": "quantum_metric",
    "general": "general",
}

_FERMI_REQUIRED_TARGETS = frozenset({
    "effective_mass",
    "boltzmann_crta",
    "ahc",
    "spin_hall",
    "linear_optics",
    "shift_current",
})


def canonicalize_target_property(target_property: str) -> str:
    key = str(target_property).strip().lower()
    if key not in TARGET_PROPERTY_ALIASES:
        raise AWError(
            ERR_INPUT_INVALID,
            f"Unsupported target_property {target_property!r}; expected one of {sorted(set(TARGET_PROPERTY_ALIASES.values()))}",
        )
    return TARGET_PROPERTY_ALIASES[key]


@dataclass
class PropertyTargetSpec:
    """Property-aware target window, band manifold, emphasized k-regions, and required operators."""

    target_property: str
    canonical_property: str
    energy_window_eV: Optional[tuple[float, float]]
    relative_window_eV: Optional[tuple[float, float]]
    target_band_indices: Optional[list[int]]
    emphasized_k_regions: list[dict[str, Any]]
    required_operators: tuple[str, ...]
    recommended_kmesh: tuple[int, int, int]
    evaluation_weighting: str = "uniform"
    energy_weights: list[list[float]] = field(default_factory=list)
    recommended_num_wann: Optional[int] = None
    fermi_energy_eV: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(asdict(self))


def _ensure_ao_model(ir_or_model: TightBindingIR | WannierModel, *, fermi_energy_eV: Optional[float] = None) -> WannierModel:
    if isinstance(ir_or_model, WannierModel):
        if fermi_energy_eV is not None and ir_or_model.fermi_energy_eV is None:
            # Return shallow copy with explicit fermi energy
            return WannierModel(
                num_wann=ir_or_model.num_wann,
                lattice=ir_or_model.lattice,
                rlat=ir_or_model.rlat,
                R=ir_or_model.R,
                deg=ir_or_model.deg,
                H_R=ir_or_model.H_R,
                S_R=ir_or_model.S_R,
                r_R=ir_or_model.r_R,
                spin_R=ir_or_model.spin_R,
                orbital_moment_R=ir_or_model.orbital_moment_R,
                centres_cart=ir_or_model.centres_cart,
                orbital_shells=ir_or_model.orbital_shells,
                extra_operators_R=ir_or_model.extra_operators_R,
                fermi_energy_eV=float(fermi_energy_eV),
                n_valence=ir_or_model.n_valence,
                semicore_excluded_bands=ir_or_model.semicore_excluded_bands,
                spin_mode=ir_or_model.spin_mode,
                dimension=ir_or_model.dimension,
                periodic_axes=ir_or_model.periodic_axes,
                position_operator_mode=ir_or_model.position_operator_mode,
                spin_operator_mode=ir_or_model.spin_operator_mode,
                provenance=dict(ir_or_model.provenance),
            )
        return ir_or_model

    if isinstance(ir_or_model, TightBindingIR):
        ir_use = ir_or_model
        if fermi_energy_eV is not None and ir_use.fermi_energy_eV is None:
            ir_use.fermi_energy_eV = float(fermi_energy_eV)
        smode, _, _ = detect_spin_mode(ir_use)
        if ir_use.spin_R is None and smode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
            spin_ops, _, _ = build_ao_spin_operators(ir_use, spin_mode=smode)
            if spin_ops is not None:
                ir_use.spin_R = spin_ops
        return WannierModel.from_tight_binding_ir(ir_use, spin_mode=smode)

    raise AWError(ERR_INPUT_INVALID, f"Expected TightBindingIR or WannierModel, got {type(ir_or_model)}")


def _coarse_grid_for_dim(model: WannierModel, base_kmesh: Optional[Sequence[int]] = None, scale: int = 1) -> tuple[int, int, int]:
    if base_kmesh is not None:
        m = [max(1, int(x)) for x in base_kmesh]
        if len(m) != 3:
            raise AWError(ERR_INPUT_INVALID, f"base_kmesh must have length 3, got {base_kmesh}")
        return tuple(max(1, m[i] * scale) if model.periodic_axes[i] else 1 for i in range(3))  # type: ignore[return-value]
    d = model.dimension
    base = 24 if d <= 1 else (8 if d == 2 else 6)
    return tuple(max(1, base * scale) if p else 1 for p in model.periodic_axes)  # type: ignore[return-value]


def _grid_kfracs(mesh: tuple[int, int, int]) -> np.ndarray:
    gx = np.arange(mesh[0], dtype=np.float64) / mesh[0]
    gy = np.arange(mesh[1], dtype=np.float64) / mesh[1]
    gz = np.arange(mesh[2], dtype=np.float64) / mesh[2]
    mx, my, mz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.column_stack([mx.ravel(), my.ravel(), mz.ravel()])


def _find_isolated_clusters(E_grid: np.ndarray, min_gap_eV: float = 0.08) -> list[tuple[int, int, float, float]]:
    """Return list of (b_lo, b_hi, e_min, e_max) clusters separated from neighbors by >= min_gap_eV."""
    nb = E_grid.shape[1]
    b_min = np.min(E_grid, axis=0)
    b_max = np.max(E_grid, axis=0)
    breaks = [0]
    for b in range(nb - 1):
        dir_gap = float(np.min(E_grid[:, b + 1] - E_grid[:, b]))
        if dir_gap >= min_gap_eV:
            breaks.append(b + 1)
    breaks.append(nb)
    clusters: list[tuple[int, int, float, float]] = []
    for i in range(len(breaks) - 1):
        lo, hi = breaks[i], breaks[i + 1] - 1
        clusters.append((lo, hi, float(b_min[lo]), float(b_max[hi])))
    return clusters


def select_property_targets(
    ir_or_model: TightBindingIR | WannierModel,
    target_property: str,
    *,
    fermi_energy_eV: Optional[float] = None,
    temperature_K: float = 300.0,
    optical_max_omega_eV: float = 3.5,
    base_kmesh: Optional[Sequence[int]] = None,
) -> PropertyTargetSpec:
    """Select property-aware energy window, target bands, emphasized k-regions, operators, and kmesh."""
    canon = canonicalize_target_property(target_property)
    model = _ensure_ao_model(ir_or_model, fermi_energy_eV=fermi_energy_eV)
    ef = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV

    if canon in _FERMI_REQUIRED_TARGETS and ef is None:
        raise AWError(
            ERR_INPUT_INVALID,
            f"Property {target_property!r} requires fermi_energy_eV (not present on model or argument; never silently defaulted to 0.0)",
        )

    interp = WannierInterpolator(model)
    probe_mesh = _coarse_grid_for_dim(model, base_kmesh=base_kmesh, scale=1)
    k_probe = _grid_kfracs(probe_mesh)
    E_probe = interp.solve_k(k_probe, return_vectors=False)

    e_center = float(ef) if ef is not None else float(0.5 * (np.min(E_probe) + np.max(E_probe)))
    notes: list[str] = []
    if ef is None:
        notes.append("fermi_energy_eV=None; window centered on spectrum midpoint without setting Ef=0.0")

    # Identify VBM/CBM relative to e_center
    below = E_probe[E_probe <= e_center]
    above = E_probe[E_probe > e_center]
    vbm = float(np.max(below)) if below.size else float(np.min(E_probe))
    cbm = float(np.min(above)) if above.size else float(np.max(E_probe))
    direct_gaps = np.min(E_probe[:, 1:] - E_probe[:, :-1], axis=0) if model.num_wann > 1 else np.array([])
    clusters = _find_isolated_clusters(E_probe, min_gap_eV=0.08)

    emphasized_k: list[dict[str, Any]] = []
    req_ops: tuple[str, ...] = ()
    eval_weight = "uniform"
    energy_weights: list[list[float]] = []
    target_bands: Optional[list[int]] = None
    rec_nw: Optional[int] = None

    # Base recommended kmesh scaled per property
    def _scaled_mesh(f1d: int, f2d: int, f3d: int) -> tuple[int, int, int]:
        if base_kmesh is not None:
            m = [max(1, int(x)) for x in base_kmesh]
            return tuple(m[i] if model.periodic_axes[i] else 1 for i in range(3))  # type: ignore[return-value]
        d = model.dimension
        val = f1d if d <= 1 else (f2d if d == 2 else f3d)
        return tuple(val if p else 1 for p in model.periodic_axes)  # type: ignore[return-value]

    if canon == "bands":
        win = (e_center - 3.0, e_center + 3.0)
        kp = generate_high_symmetry_kpath(model, points_per_segment=8)
        emphasized_k.append({"label": "high_symmetry_kpath", "k_fracs": kp["k_fracs"][::2].tolist(), "weight": 1.0})
        rec_mesh = _scaled_mesh(24, 6, 4)
        req_ops = ("projectors",)

    elif canon == "effective_mass":
        assert ef is not None
        # Locate VBM & CBM k-points
        occ_counts = np.sum(E_probe <= ef, axis=1)
        n_v = max(1, int(round(float(np.median(occ_counts)))))
        v_idx = min(model.num_wann - 1, n_v - 1)
        c_idx = min(model.num_wann - 1, n_v)
        kv_i = int(np.argmax(E_probe[:, v_idx]))
        kc_i = int(np.argmin(E_probe[:, c_idx]))
        vbm_e = float(E_probe[kv_i, v_idx])
        cbm_e = float(E_probe[kc_i, c_idx])
        win = (min(ef - 1.5, vbm_e - 0.8), max(ef + 1.5, cbm_e + 0.8))
        # Emphasize neighborhood around VBM & CBM
        edge_pts = []
        for k0 in (k_probe[kv_i], k_probe[kc_i]):
            edge_pts.append(k0.tolist())
            for ax in model.periodic_axis_indices:
                for sgn in (-0.02, 0.02):
                    kp_loc = k0.copy()
                    kp_loc[ax] = (kp_loc[ax] + sgn) % 1.0
                    edge_pts.append(kp_loc.tolist())
        emphasized_k.append({"label": "vbm_cbm_vicinity", "k_fracs": edge_pts, "weight": 3.0})
        eval_weight = "windows"
        if vbm_e < cbm_e:
            energy_weights = [
                [win[0], vbm_e - 0.35, 0.5],
                [vbm_e - 0.35, vbm_e + 0.05, 3.0],
                [cbm_e - 0.05, cbm_e + 0.35, 3.0],
                [cbm_e + 0.35, win[1], 0.5],
            ]
        rec_mesh = _scaled_mesh(32, 10, 6)
        req_ops = ("projectors",)

    elif canon == "dos":
        win = (e_center - 4.0, e_center + 4.0)
        emphasized_k.append({"label": "bz_uniform", "k_fracs": k_probe[::max(1, len(k_probe) // 16)].tolist(), "weight": 1.0})
        rec_mesh = _scaled_mesh(48, 12, 8)
        req_ops = ()

    elif canon == "boltzmann_crta":
        assert ef is not None
        kbt = KB_EV_PER_K * float(temperature_K)
        half_th = max(0.25, 4.0 * kbt)
        win = (ef - max(1.5, 10.0 * kbt), ef + max(1.5, 10.0 * kbt))
        # Locate Fermi-surface / thermal-window k-points
        near_ef = np.min(np.abs(E_probe - ef), axis=1)
        fs_idx = np.argsort(near_ef)[: min(16, len(k_probe))]
        emphasized_k.append({"label": "fermi_thermal_window", "k_fracs": k_probe[fs_idx].tolist(), "weight": 3.0})
        eval_weight = "windows"
        energy_weights = [
            [win[0], ef - half_th, 0.5],
            [ef - half_th, ef + half_th, 4.0],
            [ef + half_th, win[1], 0.5],
        ]
        rec_mesh = _scaled_mesh(48, 12, 8)
        req_ops = ("projectors",)
        notes.append(f"thermal_emphasis=[Ef-{half_th:.3f}, Ef+{half_th:.3f}] eV (T={temperature_K:.1f} K)")

    elif canon in ("ahc", "chern", "z2"):
        # Occupied manifold + topological gap
        n_occ = model.n_valence if model.n_valence is not None else int(round(float(np.median(np.sum(E_probe <= e_center, axis=1)))))
        n_occ = max(1, min(model.num_wann - 1, n_occ)) if model.num_wann > 1 else 1
        occ_clusters = [c for c in clusters if c[0] < n_occ <= c[1] + 1]
        if occ_clusters and (cbm - vbm) > 0.05:
            # Insulator / Chern / Z2: bracket occupied manifold or nearest gap-bounded cluster
            c0 = occ_clusters[0]
            target_bands = list(range(0, n_occ))
            win = (float(np.min(E_probe[:, 0])) - 0.5, float(np.max(E_probe[:, n_occ - 1])) + 0.5)
            rec_nw = n_occ
            notes.append(f"gapped_topological_manifold: bands 0..{n_occ - 1} (cluster {c0[0]}..{c0[1]})")
        else:
            win = (e_center - 4.0, e_center + 1.5)
        # Emphasize small-gap Berry curvature hotspots + TRIMs for Z2
        if model.num_wann > 1 and n_occ < model.num_wann:
            gap_k = E_probe[:, n_occ] - E_probe[:, n_occ - 1]
            hot_idx = np.argsort(gap_k)[: min(12, len(k_probe))]
            emphasized_k.append({"label": "berry_gap_hotspots", "k_fracs": k_probe[hot_idx].tolist(), "weight": 3.0})
        if canon == "z2":
            trims = generate_trims(model.periodic_axes)
            emphasized_k.append({"label": "trims", "k_fracs": trims.tolist(), "weight": 3.0})
        rec_mesh = _scaled_mesh(24, 12, 8)
        req_ops = ("r_R", "projectors") if canon in ("ahc", "chern") else ("projectors",)

    elif canon == "spin_hall":
        assert ef is not None
        win = (ef - 4.0, ef + 2.0)
        near_ef = np.min(np.abs(E_probe - ef), axis=1)
        idx_ef = np.argsort(near_ef)[: min(12, len(k_probe))]
        emphasized_k.append({"label": "shc_fermi_soc_region", "k_fracs": k_probe[idx_ef].tolist(), "weight": 2.5})
        rec_mesh = _scaled_mesh(24, 10, 6)
        req_ops = ("r_R", "spin_R", "projectors")

    elif canon in ("linear_optics", "shift_current"):
        assert ef is not None
        hw_opt = max(1.0, float(optical_max_omega_eV))
        win = (ef - hw_opt - 0.5, ef + hw_opt + 0.5)
        if model.num_wann > 1:
            n_occ = max(1, min(model.num_wann - 1, int(round(float(np.median(np.sum(E_probe <= ef, axis=1)))))))
            vgap = E_probe[:, n_occ] - E_probe[:, n_occ - 1]
            opt_idx = np.argsort(vgap)[: min(12, len(k_probe))]
            emphasized_k.append({"label": "optical_transition_zone", "k_fracs": k_probe[opt_idx].tolist(), "weight": 2.5})
        rec_mesh = _scaled_mesh(32, 12, 8)
        req_ops = ("r_R", "projectors")

    elif canon in ("flat_band", "quantum_metric"):
        # Find narrowest isolated manifold near e_center
        best_cl = min(clusters, key=lambda c: (abs(0.5 * (c[2] + c[3]) - e_center), c[3] - c[2]))
        b_lo, b_hi, c_emin, c_emax = best_cl
        target_bands = list(range(b_lo, b_hi + 1))
        rec_nw = b_hi - b_lo + 1
        pad = max(0.15, 0.25 * (c_emax - c_emin))
        win = (c_emin - pad, c_emax + pad)
        emphasized_k.append({"label": "flat_manifold_bz", "k_fracs": k_probe[::max(1, len(k_probe) // 16)].tolist(), "weight": 2.0})
        rec_mesh = _scaled_mesh(24, 12, 8)
        req_ops = ("r_R", "projectors") if canon == "quantum_metric" else ("projectors",)
        notes.append(f"isolated_narrow_manifold=bands {b_lo}..{b_hi} (width={c_emax - c_emin:.4f} eV)")

    else:  # "general"
        if (cbm - vbm) > 0.05 and below.size and above.size:
            win = (min(e_center - 2.0, vbm - 0.5), max(e_center + 2.0, cbm + 0.5))
        else:
            win = (e_center - 2.5, e_center + 2.5)
        kp = generate_high_symmetry_kpath(model, points_per_segment=6)
        emphasized_k.append({"label": "kpath_sample", "k_fracs": kp["k_fracs"][::3].tolist(), "weight": 1.0})
        rec_mesh = _scaled_mesh(24, 8, 6)
        req_ops = ("projectors",)

    rel_win = (win[0] - float(ef), win[1] - float(ef)) if ef is not None else None
    return PropertyTargetSpec(
        target_property=target_property,
        canonical_property=canon,
        energy_window_eV=(float(win[0]), float(win[1])),
        relative_window_eV=rel_win,
        target_band_indices=target_bands,
        emphasized_k_regions=emphasized_k,
        required_operators=req_ops,
        recommended_kmesh=rec_mesh,
        evaluation_weighting=eval_weight,
        energy_weights=energy_weights,
        recommended_num_wann=rec_nw,
        fermi_energy_eV=float(ef) if ef is not None else None,
        notes=notes,
    )


def _compute_hamiltonian_smoothness_jh(model: WannierModel) -> float:
    """Real-space Hamiltonian localization functional J_H = sum_{R!=0} |R_cart|^2 ||H(R)||_F^2 / (a^2 sum_R ||H(R)||_F^2)."""
    R_cart = model.R @ model.lattice_rows
    r2 = np.sum(R_cart ** 2, axis=1)
    h_w = model.H_R / model.deg[:, None, None]
    frob2 = np.sum(np.abs(h_w) ** 2, axis=(1, 2))
    total = float(np.sum(frob2))
    if total <= 1e-16:
        return 0.0
    axes = model.periodic_axis_indices
    if axes:
        a_char = float(np.mean([np.linalg.norm(model.lattice[:, ax]) for ax in axes]))
    else:
        a_char = 1.0
    a2 = max(a_char ** 2, 1e-6)
    return float(np.sum(r2 * frob2) / (a2 * total))


def _r_edge_ratio(R: np.ndarray, blocks: np.ndarray, lattice_rows: np.ndarray) -> float:
    if len(R) <= 1:
        return 0.0
    R_cart = R @ lattice_rows
    norms_r = np.linalg.norm(R_cart, axis=1)
    max_r = float(np.max(norms_r))
    if max_r <= 1e-8:
        return 0.0
    # Nearest-neighbor-only analytical TB models (single nonzero radial shell) have no tail truncation
    nonzero_r = np.unique(np.round(norms_r[norms_r > 1e-6], 4))
    if len(nonzero_r) <= 1:
        return 0.0
    blk_norms = np.max(np.abs(blocks), axis=tuple(range(1, blocks.ndim)))
    idx0 = np.where((R[:, 0] == 0) & (R[:, 1] == 0) & (R[:, 2] == 0))[0]
    o0 = float(blk_norms[idx0[0]]) if len(idx0) else float(np.max(blk_norms))
    edge = blk_norms[(norms_r >= 0.75 * max_r) & (norms_r > 1e-6)]
    o_edge = float(np.max(edge)) if len(edge) else 0.0
    return float(o_edge / max(o0, 1e-12))


def _evaluate_scalar_observable(
    model: WannierModel,
    canon: str,
    mesh: tuple[int, int, int],
    *,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    force_dd_only: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Evaluate a deterministic scalar/vector summary of the target property for error decomposition."""
    interp = WannierInterpolator(model)
    kpts = _grid_kfracs(mesh)
    ef = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV

    if canon in ("bands", "general"):
        E = interp.solve_k(kpts, return_vectors=False)
        return float(np.mean(E)), {"mean_energy_eV": float(np.mean(E)), "E_grid": E}

    if canon == "effective_mass":
        reg = get_default_registry()
        res = reg.run("effective_mass", model, kmesh=list(mesh), fermi_energy_eV=ef)
        data = res.get("data") or {}
        me = data.get("m_e_over_m0") or []
        mh = data.get("m_h_over_m0") or []
        val = float(me[0]) if (me and me[0] is not None) else (float(mh[0]) if (mh and mh[0] is not None) else 0.0)
        return val, {"m_e_over_m0": me, "m_h_over_m0": mh}

    if canon == "dos":
        reg = get_default_registry()
        res = reg.run("dos", model, kmesh=list(mesh))
        data = res.get("data") or {}
        val = float(data.get("dos_at_ef_normalized") or np.max(data.get("dos_normalized", [0.0])))
        return val, {"dos_normalized": data.get("dos_normalized"), "energies_eV": data.get("energies_eV")}

    if canon == "boltzmann_crta":
        reg = get_default_registry()
        mu_arg = [float(ef)] if ef is not None else None
        res = reg.run("boltzmann_crta", model, kmesh=list(mesh), mu_grid=mu_arg, check_convergence=False)
        data = res.get("data") or {}
        sig = np.asarray(data.get("sigma_over_tau_SI", [[0.0]]), dtype=float)
        val = float(np.trace(sig[:2, :2]) / max(1, min(2, sig.shape[0]))) if sig.ndim >= 2 else float(np.sum(sig))
        return val, {"sigma_over_tau_SI": sig.tolist()}

    if canon in ("ahc", "chern"):
        occ_use = n_occ if n_occ is not None else (model.n_valence if model.n_valence is not None else max(1, model.num_wann // 2))
        if ef is not None and n_occ is None:
            e_g = interp.solve_k(np.zeros((1, 3)), return_vectors=False)[0]
            occ_use = max(1, min(model.num_wann - 1, int(np.sum(e_g < ef)))) if model.num_wann > 1 else 1
        axes = model.periodic_axis_indices
        ax_a, ax_b = (int(axes[0]), int(axes[1])) if len(axes) >= 2 else (0, 1)
        vals_z = []
        for k in kpts:
            bc = interp.berry_curvature(k, occ_use, alpha=ax_a, beta=ax_b)
            vals_z.append(float(bc["omega_dd"] if force_dd_only else bc["omega_total"]))
        mean_om = float(np.mean(vals_z))
        return mean_om, {"omega_z_mean_A2": mean_om, "n_occ": occ_use}

    if canon == "z2":
        reg = get_default_registry()
        if "z2" in reg.list_properties():
            res = reg.run("z2", model, n_k_loop=max(8, mesh[0]), n_k_half=max(9, mesh[1] + 1), n_occ=n_occ)
            d = res.get("data") or {}
            return float(d.get("z2", 0)), d
        return 0.0, {}

    if canon == "spin_hall":
        reg = get_default_registry()
        if model.spin_R is None:
            return 0.0, {"missing_spin": True}
        res = reg.run("spin_berry_and_shc", model, kmesh=list(mesh), fermi_energy_eV=ef, check_convergence=False)
        d = res.get("data") or {}
        return float(d.get("shc", 0.0)), d

    if canon == "flat_band":
        reg = get_default_registry()
        if "flat_band_analysis" in reg.list_properties():
            res = reg.run("flat_band_analysis", model, kmesh=list(mesh), check_convergence=False)
            d = res.get("data") or {}
            if d.get("bandwidth_eV") is not None:
                return float(d["bandwidth_eV"]), d
        E = interp.solve_k(kpts, return_vectors=False)
        clusters = _find_isolated_clusters(E, min_gap_eV=0.05)
        e_ref = float(ef) if ef is not None else float(np.median(E))
        cl = min(clusters, key=lambda c: abs(0.5 * (c[2] + c[3]) - e_ref))
        bw = float(cl[3] - cl[2])
        return bw, {"bandwidth_eV": bw, "band_range": [cl[0], cl[1]]}

    if canon == "quantum_metric":
        reg = get_default_registry()
        if "quantum_metric_qgt" in reg.list_properties():
            res = reg.run("quantum_metric_qgt", model, kmesh=list(mesh), n_occ=n_occ, check_convergence=False)
            d = res.get("data") or {}
            if d.get("g_trace_mean_A2") is not None:
                return float(d["g_trace_mean_A2"]), d
        # Fallback: direct quantum metric trace proxy from D_tilde
        occ_use = n_occ if n_occ is not None else max(1, model.num_wann // 2)
        E_all, C_all = interp.solve_k(kpts, return_vectors=True)
        dHx = interp.bloch_dH(kpts, 0)
        dSx = interp.bloch_dS(kpts, 0) if model.S_R is not None else None
        g_vals = []
        for ik in range(len(kpts)):
            Dx = interp.compute_D_tilde(E_all[ik], C_all[ik], dHx[ik], dSx[ik] if dSx is not None else None)
            g_vals.append(float(np.real(np.sum(np.abs(Dx[:occ_use, occ_use:]) ** 2))))
        return float(np.mean(g_vals)), {"g_xx_dd_proxy_A2": float(np.mean(g_vals))}

    if canon in ("linear_optics", "shift_current"):
        reg = get_default_registry()
        prop_reg = canon if canon in reg.list_properties() else None
        if prop_reg is not None:
            res = reg.run(prop_reg, model, kmesh=list(mesh), fermi_energy_eV=ef, check_convergence=False)
            d = res.get("data") or {}
            raw = d.get("sigma_inter_natural", d.get("sigma_shift", [0.0]))
            if isinstance(raw, dict) and "real" in raw:
                re = np.asarray(raw["real"], dtype=float)
                im = raw.get("imag", raw.get("im"))
                arr = re + 1j * np.asarray(im, dtype=float) if im is not None else re
            else:
                arr = np.asarray(raw, dtype=float)
            return float(np.max(np.abs(arr))) if arr.size else 0.0, d
        # Velocity-squared optical transition weight proxy
        E_all, vel_all = interp.eval_E_vel_batch(kpts)
        return float(np.mean(vel_all ** 2)), {"velocity_sq_mean": float(np.mean(vel_all ** 2))}

    E = interp.solve_k(kpts, return_vectors=False)
    return float(np.mean(E)), {"mean_energy_eV": float(np.mean(E))}


def decompose_property_error(
    ao_model: WannierModel,
    wannier_model: WannierModel,
    property_name: str,
    *,
    coarse_kmesh: Optional[Sequence[int]] = None,
    fine_kmesh: Optional[Sequence[int]] = None,
    fermi_energy_eV: Optional[float] = None,
    window_eV: Optional[tuple[float, float]] = None,
    n_occ_ao: Optional[int] = None,
    n_occ_wannier: Optional[int] = None,
    tolerance_meV: float = 5.0,
) -> dict[str, Any]:
    """Decompose total property error into modeling, operator, and integration errors with remediation."""
    canon = canonicalize_target_property(property_name)
    ef = fermi_energy_eV if fermi_energy_eV is not None else (
        wannier_model.fermi_energy_eV if wannier_model.fermi_energy_eV is not None else ao_model.fermi_energy_eV
    )
    if canon in _FERMI_REQUIRED_TARGETS and ef is None:
        raise AWError(ERR_INPUT_INVALID, f"decompose_property_error({property_name!r}) requires fermi_energy_eV")

    c_mesh = _coarse_grid_for_dim(wannier_model, base_kmesh=coarse_kmesh, scale=1)
    if fine_kmesh is not None:
        f_mesh = _coarse_grid_for_dim(wannier_model, base_kmesh=fine_kmesh, scale=1)
    else:
        f_mesh = tuple(
            max(m + 4, int(math.ceil(1.5 * m))) if p else 1
            for m, p in zip(c_mesh, wannier_model.periodic_axes)
        )  # type: ignore[assignment]

    # 1. Modeling error: AO (S-metric) vs Wannier on fine grid under matching operator mode
    force_dd = (ao_model.r_R is None) or (wannier_model.r_R is None)
    k_fine = _grid_kfracs(f_mesh)
    interp_ao = WannierInterpolator(ao_model)
    interp_w = WannierInterpolator(wannier_model)
    E_ao_f, v_ao_f = interp_ao.eval_E_vel_batch(k_fine)
    E_w_f, v_w_f = interp_w.eval_E_vel_batch(k_fine)

    band_sq_errs: list[float] = []
    vel_rel_errs: list[float] = []
    for ik in range(len(k_fine)):
        ea = E_ao_f[ik]
        ew = E_w_f[ik]
        va = v_ao_f[ik]
        vw = v_w_f[ik]
        if window_eV is not None:
            mask = (ea >= window_eV[0]) & (ea <= window_eV[1])
            idx_a = np.where(mask)[0]
        elif len(ea) == len(ew):
            idx_a = np.arange(len(ea))
        else:
            lo_w, hi_w = float(np.min(ew)) - 0.1, float(np.max(ew)) + 0.1
            idx_a = np.where((ea >= lo_w) & (ea <= hi_w))[0]
            if len(idx_a) == 0:
                idx_a = np.arange(len(ea))
        if len(idx_a) == 0:
            continue
        ea_sel = ea[idx_a]
        if len(ea_sel) == len(ew):
            ii = np.arange(len(ew))
            jj = np.arange(len(ew))
        else:
            ii, jj = match_states(ea_sel[:, None] - ew[None, :], limit_meV=None)
        if len(ii):
            diffs_e = (ea_sel[ii] - ew[jj]) * 1000.0
            band_sq_errs.extend((diffs_e ** 2).tolist())
            va_m = va[idx_a[ii]]
            vw_m = vw[jj]
            vn_ao = float(np.linalg.norm(va_m))
            if vn_ao > 1e-8:
                vel_rel_errs.append(float(np.linalg.norm(va_m - vw_m) / vn_ao))

    band_rms_meV = float(np.sqrt(np.mean(band_sq_errs))) if band_sq_errs else 0.0
    vel_rel = float(np.mean(vel_rel_errs)) if vel_rel_errs else 0.0

    val_ao_f, _ = _evaluate_scalar_observable(
        ao_model, canon, f_mesh, fermi_energy_eV=ef, n_occ=n_occ_ao, force_dd_only=force_dd
    )
    val_w_f, _ = _evaluate_scalar_observable(
        wannier_model, canon, f_mesh, fermi_energy_eV=ef, n_occ=n_occ_wannier, force_dd_only=force_dd
    )
    scale_obs = max(abs(val_ao_f), abs(val_w_f), 1e-6)
    obs_mod_abs = abs(val_ao_f - val_w_f)
    obs_mod_rel = obs_mod_abs / scale_obs

    tol_meV = max(1e-6, float(tolerance_meV))
    modeling_ratio = max(band_rms_meV / tol_meV, vel_rel / 0.10, obs_mod_rel / 0.10 if canon not in ("bands", "general") else 0.0)

    # 2. Operator error: full vs approx/missing operator + R-truncation + dual-grid offgrid residual
    trunc_H = _r_edge_ratio(wannier_model.R, wannier_model.H_R, wannier_model.lattice_rows)
    trunc_r = _r_edge_ratio(wannier_model.R, wannier_model.r_R, wannier_model.lattice_rows) if wannier_model.r_R is not None else None
    trunc_spin = _r_edge_ratio(wannier_model.R, wannier_model.spin_R, wannier_model.lattice_rows) if wannier_model.spin_R is not None else None

    offgrid_errs = [
        float(rec.projection_offgrid_err)
        for rec in wannier_model.extra_operators_R.values()
        if rec.projection_offgrid_err is not None
    ]
    max_offgrid_proj_err = float(max(offgrid_errs)) if offgrid_errs else None

    op_mode_gap_abs = 0.0
    op_mode_gap_rel = 0.0
    op_missing_penalty = 0.0
    op_issues: list[str] = []

    needs_r = canon in ("ahc", "chern", "linear_optics", "shift_current", "quantum_metric", "spin_hall")
    needs_spin = canon in ("spin_hall",)

    if needs_r:
        if wannier_model.r_R is None or wannier_model.position_operator_mode == "missing":
            op_missing_penalty = max(op_missing_penalty, 1.5)
            op_issues.append("missing position operator r_R")
        elif wannier_model.position_operator_mode == "finite_diff_fallback":
            op_missing_penalty = max(op_missing_penalty, 1.1)
            op_issues.append("position operator uses finite_diff_fallback instead of exact PAO/continuum r_R")

    if needs_spin:
        if wannier_model.spin_R is None or wannier_model.spin_operator_mode == "missing":
            op_missing_penalty = max(op_missing_penalty, 1.5)
            op_issues.append("missing spin operator spin_R")
        elif wannier_model.spin_operator_mode in ("collinear_diagonal", "approx_spin_channel"):
            op_missing_penalty = max(op_missing_penalty, 0.8)
            op_issues.append(f"approximate spin_operator_mode={wannier_model.spin_operator_mode}")

    # Direct comparison between full-mode and DD-only on wannier_model when r_R is present for Berry/AHC/Chern
    if canon in ("ahc", "chern") and wannier_model.r_R is not None and wannier_model.position_operator_mode != "missing":
        val_full, _ = _evaluate_scalar_observable(wannier_model, canon, f_mesh, fermi_energy_eV=ef, n_occ=n_occ_wannier, force_dd_only=False)
        val_dd, _ = _evaluate_scalar_observable(wannier_model, canon, f_mesh, fermi_energy_eV=ef, n_occ=n_occ_wannier, force_dd_only=True)
        op_mode_gap_abs = abs(val_full - val_dd)
        op_mode_gap_rel = op_mode_gap_abs / max(abs(val_full), 1e-6)
        if wannier_model.position_operator_mode == "finite_diff_fallback":
            # Finite-diff vs exact difference cannot be zeroed without exact r_R
            op_issues.append("Berry AA/DA/bar terms depend on finite_diff_fallback connection")

    trunc_ratio = max(
        trunc_H / 0.05,
        (trunc_r / 0.05) if trunc_r is not None else 0.0,
        (trunc_spin / 0.05) if trunc_spin is not None else 0.0,
        (max_offgrid_proj_err / 0.05) if max_offgrid_proj_err is not None else 0.0,
    )
    operator_ratio = max(op_missing_penalty, trunc_ratio)

    # 3. Integration error: coarse vs fine kmesh on wannier_model
    val_w_c, _ = _evaluate_scalar_observable(
        wannier_model, canon, c_mesh, fermi_energy_eV=ef, n_occ=n_occ_wannier, force_dd_only=(wannier_model.r_R is None)
    )
    val_w_f_self, _ = _evaluate_scalar_observable(
        wannier_model, canon, f_mesh, fermi_energy_eV=ef, n_occ=n_occ_wannier, force_dd_only=(wannier_model.r_R is None)
    )
    int_abs = abs(val_w_f_self - val_w_c)
    int_rel = int_abs / max(abs(val_w_f_self), abs(val_w_c), 1e-6)
    integration_ratio = int_rel / 0.05 if wannier_model.dimension > 0 else 0.0

    # Determine dominant error source & remediation
    ratios = {
        "modeling": float(modeling_ratio),
        "operator": float(operator_ratio),
        "integration": float(integration_ratio),
    }
    max_ratio = max(ratios.values())
    if max_ratio < 1.0:
        dominant = "none"
    else:
        dominant = max(ratios, key=lambda k: ratios[k])

    remediation: list[str] = []
    if ratios["modeling"] >= 1.0:
        remediation.append(
            f"modeling_error high (band_rms={band_rms_meV:.2f} meV, vel_rel={vel_rel:.3f}): "
            "increase num_wann, widen outer/frozen energy window, or increase subspace_opt_hamiltonian_weight"
        )
    if ratios["operator"] >= 1.0:
        if op_issues:
            remediation.append(f"operator_error high ({'; '.join(op_issues)}): supply exact AO R_pos/spin_R or refine R-cutoff")
        else:
            remediation.append("operator_error high (R-truncation or off-grid projection residual): increase Wannier kmesh to expand WS R-cells")
    if ratios["integration"] >= 1.0:
        remediation.append(
            f"integration_error high (coarse {list(c_mesh)} vs fine {list(f_mesh)} rel_diff={int_rel:.3f}): "
            "refine property evaluation kmesh"
        )
    if not remediation:
        remediation.append("all error channels (modeling, operator, integration) are within target thresholds")

    op_qual = "computed"
    if op_issues:
        op_qual = "missing_operators" if any("missing" in x for x in op_issues) else "approximate"
    st = PropertyStatus(
        execution="computed",
        integration="converged" if ratios["integration"] < 1.0 else "not_converged",
        operator_quality=op_qual,
        reference_validation="reference_validated" if dominant == "none" else "failed",
        notes=remediation,
    )

    return json_sanitize({
        "property": property_name,
        "canonical_property": canon,
        "coarse_kmesh": list(c_mesh),
        "fine_kmesh": list(f_mesh),
        "modeling_error": {
            "band_rms_meV": band_rms_meV,
            "velocity_rel_err": vel_rel,
            "observable_ao_fine": val_ao_f,
            "observable_wannier_fine": val_w_f,
            "observable_abs_diff": obs_mod_abs,
            "observable_rel_diff": obs_mod_rel,
            "normalized_ratio": float(modeling_ratio),
        },
        "operator_error": {
            "r_truncation_H_edge_ratio": trunc_H,
            "r_truncation_r_edge_ratio": trunc_r,
            "r_truncation_spin_edge_ratio": trunc_spin,
            "max_offgrid_projection_err": max_offgrid_proj_err,
            "op_mode_gap_abs": op_mode_gap_abs,
            "op_mode_gap_rel": op_mode_gap_rel,
            "issues": op_issues,
            "normalized_ratio": float(operator_ratio),
        },
        "integration_error": {
            "observable_coarse": val_w_c,
            "observable_fine": val_w_f_self,
            "abs_diff": int_abs,
            "rel_diff": int_rel,
            "normalized_ratio": float(integration_ratio),
        },
        "dominant_error_source": dominant,
        "remediation": remediation,
        "status": st,
    })


def evaluate_property_aware_objective(
    ao_model: WannierModel,
    wannier_model: WannierModel,
    target_spec: PropertyTargetSpec,
    *,
    k_points: Optional[np.ndarray] = None,
    weights: Optional[Mapping[str, float]] = None,
    tolerance_meV: float = 5.0,
) -> dict[str, Any]:
    """Gauge-invariant multi-term property-aware objective combining band, operator projection, J_H, and property residual."""
    w = {
        "band": 1.0,
        "operator_projection": 0.5,
        "hamiltonian_smoothness": 0.1,
        "property_residual": 0.5,
    }
    if weights:
        for k, v in weights.items():
            w[k] = float(v)

    if k_points is None:
        base_m = list(target_spec.recommended_kmesh)
        k_indep = selection_points(base_m)
    else:
        k_indep = np.atleast_2d(np.asarray(k_points, dtype=np.float64))

    # Append emphasized k-regions from target_spec
    extra_pts: list[np.ndarray] = []
    extra_wts: list[np.ndarray] = []
    pt_weights = np.ones(len(k_indep), dtype=np.float64)
    for reg_k in target_spec.emphasized_k_regions:
        k_list = reg_k.get("k_fracs") or []
        if k_list:
            arr = np.atleast_2d(np.asarray(k_list, dtype=np.float64))
            wt = float(reg_k.get("weight", 1.0))
            extra_pts.append(arr)
            extra_wts.append(np.full(len(arr), wt, dtype=np.float64))

    if extra_pts:
        k_eval = np.vstack([k_indep, *extra_pts])
        k_wts = np.concatenate([pt_weights, *extra_wts])
    else:
        k_eval = k_indep
        k_wts = pt_weights

    interp_ao = WannierInterpolator(ao_model)
    interp_w = WannierInterpolator(wannier_model)
    E_ao, vel_ao = interp_ao.eval_E_vel_batch(k_eval)
    E_w, vel_w = interp_w.eval_E_vel_batch(k_eval)

    has_spin = (ao_model.spin_R is not None) and (wannier_model.spin_R is not None)
    if has_spin:
        S_ao_k = interp_ao.bloch_spin(k_eval)
        S_w_k = interp_w.bloch_spin(k_eval)
        _, C_ao = interp_ao.solve_k(k_eval, return_vectors=True)
        _, C_w = interp_w.solve_k(k_eval, return_vectors=True)
        s_exp_ao = np.real(np.einsum("kin,kaij,kjn->kna", C_ao.conj(), S_ao_k, C_ao))
        s_exp_w = np.real(np.einsum("kin,kaij,kjn->kna", C_w.conj(), S_w_k, C_w))
    else:
        s_exp_ao = None
        s_exp_w = None

    win = target_spec.energy_window_eV
    band_sq_weighted = 0.0
    band_wt_sum = 0.0
    vel_errs: list[float] = []
    spin_errs: list[float] = []

    for ik in range(len(k_eval)):
        ea = E_ao[ik]
        ew = E_w[ik]
        kw = float(k_wts[ik])
        if win is not None:
            idx_a = np.where((ea >= win[0]) & (ea <= win[1]))[0]
        elif len(ea) == len(ew):
            idx_a = np.arange(len(ea))
        else:
            lo_w, hi_w = float(np.min(ew)) - 0.1, float(np.max(ew)) + 0.1
            idx_a = np.where((ea >= lo_w) & (ea <= hi_w))[0]
            if len(idx_a) == 0:
                idx_a = np.arange(len(ea))
        if len(idx_a) == 0:
            continue
        ea_sel = ea[idx_a]
        if len(ea_sel) == len(ew):
            ii = np.arange(len(ew))
            jj = np.arange(len(ew))
        else:
            ii, jj = match_states(ea_sel[:, None] - ew[None, :], limit_meV=None)
        if len(ii) == 0:
            continue

        # Energy-interval weighting if configured
        e_wt = np.ones(len(ii), dtype=np.float64)
        if target_spec.energy_weights:
            for m_idx, ev in enumerate(ea_sel[ii]):
                for lo, hi, w_iv in target_spec.energy_weights:
                    if lo <= ev <= hi:
                        e_wt[m_idx] = float(w_iv)
                        break

        diffs_eV = ea_sel[ii] - ew[jj]
        band_sq_weighted += kw * float(np.sum(e_wt * (diffs_eV ** 2)))
        band_wt_sum += kw * float(np.sum(e_wt))

        # Gauge-invariant matched-band velocity Frobenius discrepancy
        va_m = vel_ao[ik, idx_a[ii]]
        vw_m = vel_w[ik, jj]
        v_norm = max(float(np.linalg.norm(va_m)), 1e-6)
        vel_errs.append(float(np.linalg.norm(va_m - vw_m) / v_norm))

        if s_exp_ao is not None and s_exp_w is not None:
            sa_m = s_exp_ao[ik, idx_a[ii]]
            sw_m = s_exp_w[ik, jj]
            s_norm = max(float(np.linalg.norm(sa_m)), 1.0)
            spin_errs.append(float(np.linalg.norm(sa_m - sw_m) / s_norm))

    tol_eV = max(1e-9, float(tolerance_meV) * 1e-3)
    band_rms_eV = math.sqrt(band_sq_weighted / band_wt_sum) if band_wt_sum > 0 else 10.0
    band_norm_err = band_rms_eV / tol_eV  # normalized to target tolerance
    vel_proj_err = float(np.mean(vel_errs)) if vel_errs else 1.0
    spin_proj_err = float(np.mean(spin_errs)) if spin_errs else 0.0
    op_proj_err = vel_proj_err + spin_proj_err

    jh_val = _compute_hamiltonian_smoothness_jh(wannier_model)

    # Target property residual
    probe_m = tuple(max(1, min(6, int(m))) if p else 1 for m, p in zip(target_spec.recommended_kmesh, wannier_model.periodic_axes))
    ef = target_spec.fermi_energy_eV
    force_dd = (ao_model.r_R is None) or (wannier_model.r_R is None)
    val_ao, _ = _evaluate_scalar_observable(ao_model, target_spec.canonical_property, probe_m, fermi_energy_eV=ef, force_dd_only=force_dd)
    val_w, _ = _evaluate_scalar_observable(wannier_model, target_spec.canonical_property, probe_m, fermi_energy_eV=ef, force_dd_only=force_dd)
    prop_residual = abs(val_ao - val_w) / max(abs(val_ao), abs(val_w), 1e-4)

    total = (
        w["band"] * band_norm_err
        + w["operator_projection"] * op_proj_err
        + w["hamiltonian_smoothness"] * jh_val
        + w["property_residual"] * prop_residual
    )
    return {
        "total_objective": float(total),
        "band_rms_eV": float(band_rms_eV),
        "band_rms_meV": float(band_rms_eV * 1000.0),
        "band_norm_err": float(band_norm_err),
        "velocity_projection_err": float(vel_proj_err),
        "spin_projection_err": float(spin_proj_err) if has_spin else None,
        "operator_projection_err": float(op_proj_err),
        "hamiltonian_smoothness_JH": float(jh_val),
        "property_residual": float(prop_residual),
        "weights": w,
    }


def _candidate_to_wannier_model(
    cand: CandidateResult,
    *,
    ir: TightBindingIR,
    ks: np.ndarray,
    mesh: list[int],
    C_train: list[np.ndarray],
    S_train: list[np.ndarray],
    kpoints: list[Any],
    cells: list[tuple[int, int, int]],
    degs: list[int],
    ef: Optional[float],
    spin_mode: SpinMode,
    spin_ao_ops: Optional[tuple[dict[tuple[int, int, int], Any], ...]],
    spin_op_mode: str,
) -> WannierModel:
    """Materialize a CandidateResult into a full WannierModel with exact/fallback operators."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        _, _, H_R_wann = write_wannier_hr(
            tmp_p / "wannier90_hr.dat",
            cand.H_k_list,
            ks,
            mesh,
            lattice_cols=ir.lattice,
        )
        pos_qual = write_wannier_tb(
            tmp_p / "wannier90_tb.dat",
            ir.lattice,
            cells,
            degs,
            H_R_wann,
            ks,
            C_train,
            cand.frames,
            S_train,
            kpoints,
            R_pos=ir.R_pos,
        )
        centres = write_centres_xyz(
            tmp_p / "wannier90_centres.xyz",
            C_train,
            cand.frames,
            S_train,
            ir.orbital_positions,
        )
        # Load back via canonical loader for guaranteed consistency
        pos_hint = "exact_continuum_ao" if pos_qual == "exact" else "finite_diff_fallback"
        wm = WannierModel.from_tb_dat(
            tmp_p / "wannier90_tb.dat",
            fermi_energy_eV=ef,
            spin_mode=spin_mode,
            position_operator_hint=pos_hint,
        )
        wm.centres_cart = centres

    if spin_ao_ops is not None:
        W_train = [C_train[k] @ cand.frames[k] for k in range(len(ks))]
        sp_rec = project_ao_operator_to_wannier(
            "spin",
            "spin",
            spin_ao_ops,
            ks_train=ks,
            W_train=W_train,
            mesh=mesh,
            lattice_cols=ir.lattice,
            hermitian=True,
            operator_quality="approximate" if spin_op_mode in ("collinear_diagonal", "approx_spin_channel") else "computed",
            cells=cells,
            degs=degs,
        )
        wm.spin_R = sp_rec.blocks_R
        wm.spin_operator_mode = spin_op_mode
        wm.extra_operators_R["spin"] = sp_rec
    return wm


@dataclass
class RefinementResult:
    best_model: WannierModel
    target_spec: PropertyTargetSpec
    candidate_ranking: list[dict[str, Any]]
    error_history: list[dict[str, Any]]
    objective_breakdown: dict[str, Any]
    status: PropertyStatus
    rounds_executed: int
    spread_stats: Optional[dict[str, Any]] = None
    orbital_char_err: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize({
            "target_spec": self.target_spec.to_dict(),
            "candidate_ranking": self.candidate_ranking,
            "error_history": self.error_history,
            "objective_breakdown": self.objective_breakdown,
            "status": self.status,
            "rounds_executed": self.rounds_executed,
            "best_model_summary": {
                "num_wann": self.best_model.num_wann,
                "dimension": self.best_model.dimension,
                "position_operator_mode": self.best_model.position_operator_mode,
                "spin_operator_mode": self.best_model.spin_operator_mode,
                "fermi_energy_eV": self.best_model.fermi_energy_eV,
            },
        })


def refine_model_for_property(
    ir_or_dir: TightBindingIR | str | Path,
    target_property: str,
    *,
    out_dir: Optional[str | Path] = None,
    base_kmesh: Optional[Sequence[int]] = None,
    candidate_specs: Optional[Sequence[CandidateSpec]] = None,
    auto_refine: bool = True,
    max_rounds: int = 2,
    fermi_energy_eV: Optional[float] = None,
    tolerance_meV: Optional[float] = None,
    subspace_opt_iters: int = 120,
    explicit_nw: Optional[int] = None,
    exact_overlaps_path: Optional[str | Path] = None,
    backend: Optional[str] = None,
) -> RefinementResult:
    """Outer property-aware refinement controller over candidate Wannier models with error-decomposition loop."""
    if isinstance(ir_or_dir, (str, Path)):
        ir = DeepHAdapter.load(ir_or_dir)
        cand_dir: Optional[Path] = Path(ir_or_dir)
    elif isinstance(ir_or_dir, TightBindingIR):
        ir = ir_or_dir
        cand_dir = Path(ir.source_dir) if ir.source_dir else None
    else:
        raise AWError(ERR_INPUT_INVALID, f"refine_model_for_property expects TightBindingIR or directory path, got {type(ir_or_dir)}")

    if fermi_energy_eV is not None and ir.fermi_energy_eV is None:
        ir.fermi_energy_eV = float(fermi_energy_eV)

    tol_meV = 5.0 if tolerance_meV is None else float(tolerance_meV)
    if not (tol_meV > 0.0):
        raise AWError(ERR_INPUT_INVALID, f"tolerance_meV must be positive, got {tol_meV}")

    ex_path: Optional[str | Path] = exact_overlaps_path
    if not ex_path:
        env_ex = os.environ.get("AW_EXACT_OVERLAPS_H5", "").strip()
        if env_ex:
            ex_path = env_ex
    if not ex_path and cand_dir is not None and (cand_dir / "exact_overlaps.h5").is_file():
        ex_path = cand_dir / "exact_overlaps.h5"

    ex_data = None
    ex_source_resolved: Optional[str] = None
    if ex_path is not None and Path(ex_path).is_file():
        ex_data = load_exact_overlaps_h5(ex_path, counts=ir.counts, spinful=ir.spinful)
        if ir.R_pos is None:
            ir.R_pos = ex_data["R_pos"]
        ex_source_resolved = str(Path(ex_path).resolve())

    ao_model = _ensure_ao_model(ir, fermi_energy_eV=fermi_energy_eV)
    spin_mode, _, trs_err = detect_spin_mode(ir)
    spin_ao_ops = ir.spin_R
    spin_op_mode = "exact_ao_projected" if spin_ao_ops is not None else "missing"
    if spin_ao_ops is None and spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
        spin_ao_ops, spin_op_mode, _ = build_ao_spin_operators(ir, spin_mode=spin_mode)

    target_spec = select_property_targets(
        ao_model,
        target_property,
        fermi_energy_eV=fermi_energy_eV,
        base_kmesh=base_kmesh,
    )
    ef = target_spec.fermi_energy_eV
    eff_ef = ef if ef is not None else float(0.5 * sum(target_spec.energy_window_eV or (0.0, 0.0)))

    # Initial mesh (capped cleanly for tractable Wannierization; refined by outer loop if needed)
    if base_kmesh is not None:
        cur_mesh = [max(1, int(x)) if ao_model.periodic_axes[i] else 1 for i, x in enumerate(base_kmesh)]
    else:
        cur_mesh = recommend_kmesh(list(ao_model.periodic_axes), ir.rlat, ir.n_ao)

    win = target_spec.energy_window_eV
    assert win is not None
    ham_weight = 0.08 if target_spec.canonical_property in ("ahc", "chern", "z2", "boltzmann_crta", "effective_mass", "quantum_metric") else 0.05
    nw_hint = explicit_nw if explicit_nw is not None else target_spec.recommended_num_wann
    max_r = max(1, int(max_rounds)) if auto_refine else 1

    error_history: list[dict[str, Any]] = []
    best_model: Optional[WannierModel] = None
    best_cand_final: Optional[CandidateResult] = None
    best_obj: dict[str, Any] = {}
    ranking_table: list[dict[str, Any]] = []
    rounds_run = 0

    eval_cfg = EvaluationConfig(
        weighting=target_spec.evaluation_weighting,
        energy_weights=target_spec.energy_weights,
    )
    sel_eval = Evaluator(eval_cfg)
    backend_obj = resolve_backend(str(backend) if backend is not None else "auto", ir.n_ao)
    nb = min(ir.n_ao, max(2, ir.n_ao if ir.n_ao <= 256 else 48))
    spinful_nc = spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC)
    trs_enforce = bool(spin_mode == SpinMode.NONCOLLINEAR and trs_err < 1e-4)

    for rnd in range(1, max_r + 1):
        rounds_run = rnd
        ks = construct_kmesh(cur_mesh)
        E_train, C_train, S_train, _, _ = _solve_k_grid(ir, ks, backend_obj, eff_ef, nb, window=win)

        if target_spec.target_band_indices is not None and all(
            len(e) > max(target_spec.target_band_indices) for e in E_train
        ):
            target_ids = [list(target_spec.target_band_indices) for _ in E_train]
        else:
            target_ids = [[int(i) for i in np.where((e >= win[0]) & (e <= win[1]))[0]] for e in E_train]
        if not any(target_ids):
            # Fallback to nearest bands around eff_ef
            target_ids = [[int(np.argmin(np.abs(e - eff_ef)))] for e in E_train]

        frozen_ids = [list(t) for t in target_ids]
        active_ids, _, _ = detect_semicore_exclusion(E_train, target_ids)

        ex_ov_fn = None
        if ex_data is not None:
            ex_b = ex_data["b_vectors"]
            ex_I_R = ex_data["I_R"]

            def _exact_ov(
                ik: int,
                jk: int,
                b_vec: np.ndarray,
                *,
                _C=C_train,
                _ks=ks,
                _ex_b=ex_b,
                _ex_I_R=ex_I_R,
            ) -> np.ndarray:
                d_pos = np.linalg.norm(_ex_b - b_vec[None, :], axis=1)
                d_neg = np.linalg.norm(_ex_b + b_vec[None, :], axis=1)
                i_pos = int(np.argmin(d_pos))
                i_neg = int(np.argmin(d_neg))
                if d_pos[i_pos] < 1e-5:
                    blocks = _ex_I_R[i_pos]
                    k_eval = _ks[jk]
                    conj_blocks = False
                elif d_neg[i_neg] < 1e-5:
                    blocks = _ex_I_R[i_neg]
                    k_eval = _ks[jk]
                    conj_blocks = True
                else:
                    return midpoint_overlap(
                        _C[ik], _C[jk], ir.S_R, _ks[ik], ir.rlat, ir.orbital_positions, b_vec
                    )
                n_ao_loc = _C[ik].shape[0]
                I_k = np.zeros((n_ao_loc, n_ao_loc), dtype=np.complex128)
                for r_vec, mat in blocks.items():
                    m_use = mat.conj() if conj_blocks else mat
                    ph = np.exp(2j * np.pi * (k_eval[0] * r_vec[0] + k_eval[1] * r_vec[1] + k_eval[2] * r_vec[2]))
                    I_k += ph * m_use.toarray()
                return _C[ik].conj().T @ I_k @ _C[jk]

            ex_ov_fn = _exact_ov

        kpoints = build_kpoints(
            cur_mesh,
            ir.rlat,
            C_train,
            ir.S_R,
            ir.orbital_positions,
            exact_overlap_fn=ex_ov_fn,
        )
        cells, degs, _ = compute_ws_cells(ir.lattice, cur_mesh)

        sel_pts = selection_points(cur_mesh)
        E_sel, _, _, _, _ = _solve_k_grid(ir, sel_pts, backend_obj, eff_ef, nb, window=win)
        sel_refs = [[float(x) for x in e[(e >= win[0]) & (e <= win[1])]] for e in E_sel]
        if not any(sel_refs):
            sel_refs = [[float(e[np.argmin(np.abs(e - eff_ef))])] for e in E_sel]
        sel_full = [[float(x) for x in e] for e in E_sel]

        t_vals = [float(e[i]) for e, tids in zip(E_train, target_ids) for i in tids]
        span_eV = (max(t_vals) - min(t_vals)) if t_vals else 4.0

        if candidate_specs is not None:
            specs = list(candidate_specs)
        else:
            gen = CandidateGenerator()
            specs = gen.generate(
                ir,
                E_train,
                C_train,
                S_train,
                target_ids,
                nb=nb,
                spinful=spinful_nc,
                target_span_eV=span_eV,
                explicit_nw=nw_hint,
                hamiltonian_weight=ham_weight,
            )

        scheduler = SuccessiveHalvingScheduler(
            eta=2,
            rung0_iters=min(30, int(subspace_opt_iters)),
            rung1_iters=int(subspace_opt_iters),
            optimizer="lbfgs",
        )
        winner, all_records = scheduler.run(
            specs,
            ir=ir,
            ks=ks,
            mesh=cur_mesh,
            E_list=E_train,
            C_list=C_train,
            S_list=S_train,
            kpoints=kpoints,
            frozen_ids=frozen_ids,
            target_ids=target_ids,
            active_ids=active_ids,
            eff_ef=eff_ef,
            true_ef=ef,
            sel_points=sel_pts,
            sel_ref_targets=sel_refs,
            sel_ref_full=sel_full,
            sel_window=win,
            sel_hw=0.5 * (win[1] - win[0]),
            sel_evaluator=sel_eval,
            tolerance_meV=tol_meV,
            hamiltonian_scale_eV=max(1.0, span_eV),
            trs_enforce=trs_enforce,
            early_stop=True,
        )

        # Evaluate top unique candidates with the property-aware multi-term objective
        rung1_cands: dict[str, CandidateResult] = {}
        for rec in all_records:
            prev = rung1_cands.get(rec.spec.candidate_id)
            if prev is None or rec.rung >= prev.rung:
                rung1_cands[rec.spec.candidate_id] = rec
        # Always include winner
        rung1_cands[winner.spec.candidate_id] = winner

        round_candidates: list[tuple[float, CandidateResult, WannierModel, dict[str, Any]]] = []
        for cid_k, cand_res in rung1_cands.items():
            wm_cand = _candidate_to_wannier_model(
                cand_res,
                ir=ir,
                ks=ks,
                mesh=cur_mesh,
                C_train=C_train,
                S_train=S_train,
                kpoints=kpoints,
                cells=cells,
                degs=degs,
                ef=ef,
                spin_mode=spin_mode,
                spin_ao_ops=spin_ao_ops,
                spin_op_mode=spin_op_mode,
            )
            obj = evaluate_property_aware_objective(
                ao_model,
                wm_cand,
                target_spec,
                k_points=holdout_points(cur_mesh) if any(m > 1 for m in cur_mesh) else ks,
                tolerance_meV=tol_meV,
            )
            round_candidates.append((obj["total_objective"], cand_res, wm_cand, obj))

        round_candidates.sort(key=lambda x: x[0])
        _, best_cand, best_model_r, best_obj_r = round_candidates[0]
        if ex_source_resolved is not None:
            best_model_r.provenance["exact_overlaps_source"] = ex_source_resolved
        best_model = best_model_r
        best_cand_final = best_cand
        best_obj = best_obj_r

        ranking_table = [
            {
                "round": rnd,
                "rank": idx + 1,
                "candidate_id": c_res.spec.candidate_id,
                "num_wann": c_res.spec.num_wann,
                "init_method": c_res.spec.init_method,
                "opt_mode": c_res.spec.opt_mode,
                "kmesh": list(cur_mesh),
                "selection_rms_meV": c_res.selection_rms_meV,
                "spread_mean": c_res.spread_mean,
                "total_objective": obj_d["total_objective"],
                "band_rms_meV": obj_d["band_rms_meV"],
                "operator_projection_err": obj_d["operator_projection_err"],
                "hamiltonian_smoothness_JH": obj_d["hamiltonian_smoothness_JH"],
                "property_residual": obj_d["property_residual"],
            }
            for idx, (_, c_res, _, obj_d) in enumerate(round_candidates)
        ]

        # Run error-decomposition feedback loop on current best
        decomp = decompose_property_error(
            ao_model,
            best_model,
            target_property,
            coarse_kmesh=cur_mesh,
            fermi_energy_eV=ef,
            window_eV=win,
            tolerance_meV=tol_meV,
        )
        decomp["round"] = rnd
        decomp["kmesh_used"] = list(cur_mesh)
        decomp["best_candidate_id"] = best_cand.spec.candidate_id
        error_history.append(decomp)

        dom = decomp["dominant_error_source"]
        if not auto_refine or dom == "none" or rnd >= max_r:
            break

        # If operator error is due to missing/finite-diff local input operators (unfixable by kmesh/search),
        # still refine the largest fixable channel (modeling or integration) if it exceeds 1.0.
        eff_dom = dom
        if dom == "operator":
            issues = decomp.get("operator_error", {}).get("issues") or []
            if any("finite_diff_fallback" in s or "missing" in s for s in issues):
                m_rat = float(decomp.get("modeling_error", {}).get("normalized_ratio", 0.0))
                i_rat = float(decomp.get("integration_error", {}).get("normalized_ratio", 0.0))
                if m_rat >= 1.0 or i_rat >= 1.0:
                    eff_dom = "modeling" if m_rat >= i_rat else "integration"
                else:
                    break

        # Adjust outer refinement configuration based on dominant fixable error source
        if eff_dom == "modeling":
            if nw_hint is not None:
                nw_hint = min(nb, nw_hint + (2 if spinful_nc else 1))
            ham_weight = min(0.3, ham_weight * 2.0)
            win = (win[0] - 0.5, win[1] + 0.5)
            target_spec.energy_window_eV = win
            subspace_opt_iters = int(subspace_opt_iters * 1.5)
        elif eff_dom == "integration":
            cur_mesh = [
                min(16, max(m + 2, int(math.ceil(1.5 * m)))) if p else 1
                for m, p in zip(cur_mesh, ao_model.periodic_axes)
            ]
        else:  # "operator" (R-truncation / offgrid projection)
            cur_mesh = [
                min(16, max(m + 2, int(math.ceil(1.5 * m)))) if p else 1
                for m, p in zip(cur_mesh, ao_model.periodic_axes)
            ]

    assert best_model is not None
    last_st = PropertyStatus(**error_history[-1]["status"])
    final_st = aggregate_status([last_st])
    spread_stats_out = (
        {
            "spread_mean": best_cand_final.spread_mean,
            "spread_max": best_cand_final.spread_max,
            "omega_total": best_cand_final.omega_total,
            "omega_i": best_cand_final.omega_i,
            "omega_tilde": best_cand_final.omega_tilde,
        }
        if best_cand_final is not None
        else None
    )
    res_obj = RefinementResult(
        best_model=best_model,
        target_spec=target_spec,
        candidate_ranking=ranking_table,
        error_history=error_history,
        objective_breakdown=best_obj,
        status=final_st,
        rounds_executed=rounds_run,
        spread_stats=spread_stats_out,
        orbital_char_err=best_cand_final.orbital_char_err if best_cand_final is not None else None,
    )

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        from .backends.external import export_model_centres_xyz, export_model_hr, export_model_tb

        export_model_hr(best_model, out_p / "wannier90_hr.dat")
        export_model_tb(best_model, out_p / "wannier90_tb.dat")
        export_model_centres_xyz(best_model, out_p / "wannier90_centres.xyz")
        if best_model.spin_R is not None:
            ks_out = construct_kmesh(cur_mesh)
            sk = WannierInterpolator(best_model).bloch_spin(ks_out)
            write_wannier_spn(out_p / "wannier90.spn", [sk[i] for i in range(len(ks_out))], input_is_spin_half=True)
        (out_p / "refine_report.json").write_text(json.dumps(res_obj.to_dict(), indent=2), encoding="utf-8")
        if ranking_table:
            fieldnames = list(ranking_table[0].keys())
            with (out_p / "candidate_ranking.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for row in ranking_table:
                    writer.writerow(row)

    return res_obj
