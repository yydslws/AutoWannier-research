"""Direction A: DeepH-native sparse S-metric low-energy Hamiltonian and operator reduction.

Given a sparse non-orthogonal DeepH model (H_DeepH(k), S(k)) with optional physical
operators (r_AO(k), s_AO(k)), this module constructs a low-dimensional projection
basis W(k) in C^{n_ao x n_w} satisfying strict S-orthonormality:

    W(k)^dagger S(k) W(k) = I_{n_w}

and projects the effective Hamiltonian and physical operators strictly in sparse
O(nnz(S) * n_w) arithmetic without forming dense O(n_ao^2) matrices or O(n_ao^3)
Lowdin S^(1/2) decompositions:

    H_eff(k) = W(k)^dagger H_DeepH(k) W(k)
    O_eff(k) = W(k)^dagger O_AO(k) W(k)

Key design properties:
  - Uses sparse dual-basis SCDM-M (Y = S * C, O(nnz(S) * n_b)) with optional exact
    frozen-subspace completion and joint Stiefel/unitary spread optimization.
  - Quantifies compression ratio, S-orthonormality residual, subspace projector
    leakage, independent off-grid band accuracy, AO-vs-reduced speedup, and
    downstream physical property preservation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from .adapters.deeph import detect_dimensionality, detect_spin_mode
from .backends.eigensolver import resolve_backend
from .interpolation import WannierInterpolator, generate_high_symmetry_kpath
from .ir import AWError, ERR_EMPTY_WINDOW, ERR_USAGE, SpinMode, TightBindingIR
from .metrics import match_states
from .model import WannierModel
from .operators import build_ao_spin_operators
from .properties.registry import json_sanitize
from .wannier.export import _bloch_to_hr_blocks, compute_ws_cells
from .wannier.init import (
    detect_isolated_manifold,
    detect_semicore_exclusion,
    scdm_weights,
    select_columns,
)
from .wannier.kmesh import build_kpoints, clamp_overlaps, construct_kmesh
from .wannier.optimize import optimize_damped_smv, optimize_joint_manifold, optimize_mlwf
from .wannier.spread import per_orbital_spreads


def bloch_sparse(
    blocks: dict[tuple[int, int, int], sp.csc_matrix],
    k_frac: Sequence[float],
    *,
    hermitian: bool = True,
) -> sp.csc_matrix:
    """Assemble sparse Bloch matrix M(k) = sum_R exp(2*pi*i * k.R) M(R) without densifying."""
    kf = np.asarray(k_frac, dtype=np.float64).reshape(3)
    acc: Optional[sp.csc_matrix] = None
    for R, mat in blocks.items():
        phase = complex(np.exp(2j * np.pi * (kf[0] * R[0] + kf[1] * R[1] + kf[2] * R[2])))
        term = mat * phase
        acc = term if acc is None else (acc + term)
    assert acc is not None
    acc = acc.tocsc()
    if hermitian:
        acc = (0.5 * (acc + acc.getH())).tocsc()
    return acc


def sparse_s_orthonormalize(
    W_raw: np.ndarray,
    S_k: sp.spmatrix | np.ndarray,
) -> tuple[np.ndarray, float]:
    """Enforce W^dagger S W = I via tiny (n_w x n_w) metric Cholesky/eigh, strictly O(nnz(S)*n_w)."""
    SW = S_k @ W_raw
    G = W_raw.conj().T @ SW
    G = 0.5 * (G + G.conj().T)
    evals, evecs = la.eigh(G)
    min_ev = float(np.min(evals))
    if min_ev <= 1e-12:
        raise AWError(ERR_USAGE, f"Rank-deficient projection basis in S-metric: min eig(W^H S W) = {min_ev:.3e}")
    inv_sqrt = evecs @ ((1.0 / np.sqrt(evals))[:, None] * evecs.conj().T)
    W = W_raw @ inv_sqrt
    err = float(np.max(np.abs(W.conj().T @ (S_k @ W) - np.eye(W.shape[1]))))
    return W, err


def sparse_subspace_projector_leakage(
    C_target: np.ndarray,
    W_k: np.ndarray,
    S_k: sp.spmatrix | np.ndarray,
) -> float:
    """Compute exact S-metric projector leakage || (I - W W^dagger S) C_target ||_S / sqrt(n_target)."""
    if C_target.shape[1] == 0:
        return 0.0
    SC = S_k @ C_target
    ov = W_k.conj().T @ SC  # (n_w, n_t)
    # Direct residual R = (I - W W^dagger S) C_target avoids sqrt(eps_mach) catastrophic cancellation
    R = C_target - W_k @ ov
    SR = S_k @ R
    nt = C_target.shape[1]
    res_sq = max(0.0, float(np.real(np.sum(R.conj() * SR))))
    return float(np.sqrt(res_sq / max(1, nt)))


def _polar_unitary(A: np.ndarray) -> tuple[np.ndarray, float]:
    U, s, Vh = la.svd(A, full_matrices=False)
    return U @ Vh, float(np.min(s)) if s.size else 0.0


def _complete_frozen_subspace(
    X_col: np.ndarray,
    frozen_indices: list[int],
    nw: int,
    *,
    active_indices: Optional[list[int]] = None,
) -> np.ndarray:
    """Build (nb, nw) isometric U containing frozen_indices exactly and aligning complement to X_col."""
    nb = X_col.shape[0]
    nf = len(frozen_indices)
    if nf > nw:
        raise AWError(ERR_USAGE, f"Frozen band count ({nf}) exceeds num_wann ({nw})")
    if nf == 0:
        U, _ = _polar_unitary(X_col)
        return U
    F = np.zeros((nb, nf), dtype=np.complex128)
    for j, idx in enumerate(frozen_indices):
        F[idx, j] = 1.0
    if nf == nw:
        G_align, _ = _polar_unitary(F.conj().T @ X_col)
        return F @ G_align
    frozen_set = set(frozen_indices)
    pool = sorted(set(active_indices) | frozen_set) if active_indices is not None else list(range(nb))
    unfrozen = [i for i in pool if i not in frozen_set]
    nr = nw - nf
    if len(unfrozen) < nr:
        unfrozen = [i for i in range(nb) if i not in frozen_set]
    X_un = X_col[unfrozen, :]
    Uu, su, _ = la.svd(X_un, full_matrices=False)
    if Uu.shape[1] < nr:
        raise AWError(ERR_USAGE, f"Insufficient unfrozen rank ({Uu.shape[1]} < {nr})")
    free = np.zeros((nb, nr), dtype=np.complex128)
    free[unfrozen, :] = Uu[:, :nr]
    Q = np.hstack([F, free])
    G_align, _ = _polar_unitary(Q.conj().T @ X_col)
    return Q @ G_align


def _realspace_operator_from_k(
    O_k: Sequence[np.ndarray],
    k_fracs: np.ndarray,
    R_grid: np.ndarray,
    deg: np.ndarray,
) -> np.ndarray:
    """Inverse Fourier transform O(R) = (1/Nk) sum_k exp(-2*pi*i * k.R) O(k), weighted by 1/deg? No: store un-divided O(R) matching WannierModel."""
    # Note: WannierModel evaluates O(k) = sum_R (1/deg[R]) exp(2*pi*i k.R) O(R).
    # For a uniform WS grid where sum_{R in WS equiv} 1/deg = 1, the unweighted FT
    # O(R) = (1/Nk) sum_k exp(-2*pi*i k.R) O(k) reconstructs O(k) exactly on the training grid
    # when deg is accounted for by averaging WS images (matching compute_realspace_h_wann).
    nk = len(O_k)
    nw = O_k[0].shape[0]
    O_stack = np.asarray(O_k, dtype=np.complex128)  # (nk, nw, nw)
    phases = np.exp(-2j * np.pi * (R_grid @ k_fracs.T)) / float(nk)  # (nR, nk)
    O_R = np.tensordot(phases, O_stack, axes=([1], [0]))  # (nR, nw, nw)
    return O_R


@dataclass
class DeepHReductionResult:
    """Structured output of DeepH-native sparse low-energy Hamiltonian reduction."""

    model: WannierModel
    W_k: list[np.ndarray]  # list of (n_ao, n_w) S-orthonormal AO projection bases
    U_k: list[np.ndarray]  # list of (n_b, n_w) Bloch-to-Wannier matrices
    E_k: list[np.ndarray]  # list of (n_b,) low-energy eigenvalues
    C_k: list[np.ndarray]  # list of (n_ao, n_b) low-energy eigenvectors
    k_fracs: np.ndarray
    kmesh: list[int]
    audit: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return json_sanitize(self.audit)


def reduce_deeph_hamiltonian(
    ir: TightBindingIR,
    *,
    num_wann: int,
    kmesh: Optional[Sequence[int]] = None,
    target_window_eV: Optional[tuple[float, float]] = None,
    target_halfwidth_eV: Optional[float] = None,
    num_band: Optional[int] = None,
    backend_name: str = "auto",
    scdm_kernel: str = "auto",
    scdm_sigma: float = 2.0,
    optimize_mode: str = "joint_manifold",
    smv_warmup_iters: int = 40,
    opt_iters: int = 120,
    opt_seconds: float = 30.0,
    hamiltonian_weight: float = 0.05,
    reference_W_k: Optional[list[np.ndarray]] = None,
    reference_S_k: Optional[list[sp.csc_matrix]] = None,
    validate_offgrid: bool = True,
    n_offgrid_k: int = 8,
    benchmark_speedup: bool = True,
) -> DeepHReductionResult:
    """Construct a low-dimensional S-orthonormal effective model H_eff(k) = W^dagger H_DeepH W.

    Strictly avoids dense O(n_ao^2) arrays and O(n_ao^3) Lowdin S^(1/2) decompositions when
    operating in sparse mode (uses dual-basis SCDM-M Y = S*C and sparse S-metric matvecs).
    """
    t_start = time.perf_counter()
    dim, periodic_axes = detect_dimensionality(ir)
    spin_mode, _, _ = detect_spin_mode(ir)

    if kmesh is None:
        mesh = [6 if periodic_axes[0] else 1, 6 if periodic_axes[1] else 1, 6 if periodic_axes[2] else 1]
    else:
        mesh = [max(1, int(x)) for x in kmesh]
    k_fracs = construct_kmesh(mesh)
    nk = len(k_fracs)

    ef = ir.fermi_energy_eV
    if target_window_eV is not None:
        win_lo, win_hi = float(target_window_eV[0]), float(target_window_eV[1])
    elif target_halfwidth_eV is not None:
        if ef is None:
            raise AWError(ERR_USAGE, "target_halfwidth_eV requires ir.fermi_energy_eV")
        win_lo, win_hi = float(ef) - float(target_halfwidth_eV), float(ef) + float(target_halfwidth_eV)
    else:
        if ef is None:
            raise AWError(ERR_USAGE, "Provide target_window_eV, target_halfwidth_eV, or ir.fermi_energy_eV")
        win_lo, win_hi = float(ef) - 2.0, float(ef) + 2.0

    nw = int(num_wann)
    if nw < 1 or nw > ir.n_ao:
        raise AWError(ERR_USAGE, f"num_wann={nw} out of range 1..{ir.n_ao}")

    nb_req = int(num_band) if num_band is not None else min(ir.n_ao, max(nw + 8, int(round(1.6 * nw))))
    backend = resolve_backend(backend_name, ir.n_ao)

    # 1. Sparse Bloch assembly + generalized low-energy eigen-decomposition H C = S C E
    t_solve0 = time.perf_counter()
    H_k_sp: list[sp.csc_matrix] = []
    S_k_sp: list[sp.csc_matrix] = []
    E_k: list[np.ndarray] = []
    C_k: list[np.ndarray] = []
    sigma_shift = float(ef) if ef is not None else 0.5 * (win_lo + win_hi)
    for ik in range(nk):
        Hk = bloch_sparse(ir.H_R, k_fracs[ik], hermitian=True)
        Sk = bloch_sparse(ir.S_R, k_fracs[ik], hermitian=True)
        H_k_sp.append(Hk)
        S_k_sp.append(Sk)
        res = backend.solve_k(Hk, Sk, sigma_shift, nb_req, window=(win_lo, win_hi))
        E_k.append(np.asarray(res.energies, dtype=np.float64))
        C_k.append(np.asarray(res.vectors, dtype=np.complex128))
    solve_seconds = time.perf_counter() - t_solve0

    # Harmonize common band count across k-points (sparse bracketing may return extra bands)
    nb_common = min(c.shape[1] for c in C_k)
    if nb_common < nw:
        raise AWError(ERR_USAGE, f"Solved band count ({nb_common}) < num_wann ({nw})")
    if any(c.shape[1] != nb_common for c in C_k):
        # Keep nb_common bands closest to target window center at each k
        w_mid = 0.5 * (win_lo + win_hi)
        for ik in range(nk):
            if C_k[ik].shape[1] > nb_common:
                order = np.sort(np.argsort(np.abs(E_k[ik] - w_mid))[:nb_common])
                E_k[ik] = E_k[ik][order]
                C_k[ik] = C_k[ik][:, order]

    # Identify frozen target indices per k
    frozen_list: list[list[int]] = []
    n_target_total = 0
    for ik in range(nk):
        fz = [int(i) for i, ev in enumerate(E_k[ik]) if win_lo <= ev <= win_hi]
        if len(fz) > nw:
            # Keep nw bands closest to Ef / window midpoint so reduction stays feasible
            w_mid = float(ef) if ef is not None else 0.5 * (win_lo + win_hi)
            fz = sorted(sorted(fz, key=lambda idx: abs(E_k[ik][idx] - w_mid))[:nw])
        frozen_list.append(fz)
        n_target_total += len(fz)
    if n_target_total == 0:
        raise AWError(ERR_EMPTY_WINDOW, f"No eigenstates inside target window [{win_lo:.3f}, {win_hi:.3f}] eV")

    # Exclude deep semicore bands separated by >= 6 eV below target states so erfc SCDM never
    # pulls -30..-60 eV core bands into the low-energy subspace.
    active_ids, semicore_cutoff_eV, semicore_excluded = detect_semicore_exclusion(E_k, frozen_list)

    # Check if a cleanly gapped isolated composite band manifold of exact size nw encloses the target window
    iso_manifold = detect_isolated_manifold(E_k, frozen_list, min_direct_gap_eV=0.45, max_nw=max(64, nw))
    used_isolated_manifold = False
    if iso_manifold is not None and (iso_manifold[1] - iso_manifold[0] + 1) == nw:
        iso_list = list(range(iso_manifold[0], iso_manifold[1] + 1))
        frozen_list = [iso_list for _ in range(nk)]
        used_isolated_manifold = True

    # 2. Sparse dual-basis SCDM-M (Y = S * C, strictly O(nnz(S)*nb)) OR sparse S-metric reference projection
    t_init0 = time.perf_counter()
    if reference_W_k is not None:
        if len(reference_W_k) != nk:
            raise AWError(ERR_USAGE, f"reference_W_k length ({len(reference_W_k)}) != nk ({nk})")
        U_init: list[np.ndarray] = []
        for ik in range(nk):
            if reference_S_k is not None:
                SW_raw = S_k_sp[ik] @ reference_W_k[ik]
                G_m = reference_W_k[ik].conj().T @ SW_raw
                G_m = 0.5 * (G_m + G_m.conj().T)
                gv, gu = la.eigh(G_m)
                g_inv = gu @ ((1.0 / np.sqrt(np.maximum(gv, 1e-12)))[:, None] * gu.conj().T)
                A_ref = (C_k[ik].conj().T @ SW_raw) @ g_inv
            else:
                A_ref = C_k[ik].conj().T @ (S_k_sp[ik] @ reference_W_k[ik])
            U_init.append(_complete_frozen_subspace(A_ref, frozen_list[ik], nw, active_indices=active_ids[ik]))
        init_method = "sparse_s_reference"
    else:
        # Auto kernel: if deep non-semicore bands extend > 5 eV below win_lo (e.g., hBN/Si s-bands),
        # use Gaussian centered on the target window so SCDM does not waste orbitals on deep bands.
        min_act_e = min(float(E_k[ik][active_ids[ik][0]]) for ik in range(nk) if active_ids[ik])
        if scdm_kernel == "auto":
            if (win_lo - min_act_e) > 5.0:
                kernel_use = "gaussian"
                mu_scdm = 0.5 * (win_lo + win_hi)
                sigma_use = max(float(scdm_sigma), 0.75 * (win_hi - win_lo))
            else:
                kernel_use = "erfc"
                mu_scdm = win_hi
                sigma_use = float(scdm_sigma)
        else:
            kernel_use = scdm_kernel
            mu_scdm = 0.5 * (win_lo + win_hi) if kernel_use == "gaussian" else win_hi
            sigma_use = float(scdm_sigma)

        X_list: list[np.ndarray] = []
        for ik in range(nk):
            if used_isolated_manifold:
                w_k = np.zeros(nb_common, dtype=np.float64)
                w_k[frozen_list[ik]] = 1.0
            else:
                w_k = scdm_weights(E_k[ik], kernel_use, mu_scdm, sigma_use)
                if semicore_excluded > 0:
                    act_mask = np.zeros(nb_common, dtype=bool)
                    act_mask[active_ids[ik]] = True
                    w_k = np.where(act_mask, w_k, 0.0)
            # Sparse dual basis Y = S(k) * C(k) — zero dense S^(1/2)
            Y_k = S_k_sp[ik] @ C_k[ik]  # (n_ao, nb)
            X_k = (Y_k * w_k[None, :]).conj().T  # (nb, n_ao)
            X_list.append(X_k)
        anchor_row, _ = select_columns(X_list, nw, anchor="optimal")
        cols = anchor_row["columns"]
        U_init = []
        for ik in range(nk):
            U_init.append(_complete_frozen_subspace(X_list[ik][:, cols], frozen_list[ik], nw, active_indices=active_ids[ik]))
        init_method = "sparse_dual_scdm_isolated" if used_isolated_manifold else f"sparse_dual_scdm_{kernel_use}"
    init_seconds = time.perf_counter() - t_init0

    # 3. Build midpoint finite-difference overlaps M(k, b) strictly via sparse S(k) matvecs
    t_ov0 = time.perf_counter()
    K_pts_raw = build_kpoints(
        mesh,
        ir.rlat,
        C_k,
        ir.S_R,
        ir.orbital_positions,
    )
    K_pts, smax_ov, n_clamped_ov = clamp_overlaps(K_pts_raw, apply=True)
    ov_audit = {
        "max_sv_before_clamp": float(smax_ov),
        "n_edges_clamped": int(n_clamped_ov),
        "n_neighbors": int(K_pts[0].n_neighbors) if K_pts else 0,
    }
    overlap_seconds = time.perf_counter() - t_ov0

    # 4. Subspace / gauge optimization
    t_opt0 = time.perf_counter()
    opt_audit: dict[str, Any] = {"mode": optimize_mode}
    if optimize_mode == "none" or opt_iters <= 0:
        U_opt = U_init
    elif optimize_mode == "mlwf":
        U_opt, opt_audit = optimize_mlwf(
            K_pts,
            U_init,
            iterations=int(opt_iters),
            seconds=float(opt_seconds),
        )
    else:
        U_start = U_init
        smv_audit: Optional[dict[str, Any]] = None
        if not used_isolated_manifold and int(smv_warmup_iters) > 0:
            U_start, smv_audit = optimize_damped_smv(
                K_pts,
                U_init,
                frozen_list,
                frozen_list,
                energies=E_k,
                active_ids=active_ids,
                iterations=int(smv_warmup_iters),
                seconds=min(15.0, float(opt_seconds) * 0.25),
            )
        eff_hw = 0.0 if used_isolated_manifold else float(hamiltonian_weight)
        U_opt, opt_audit = optimize_joint_manifold(
            K_pts,
            U_start,
            frozen_list,
            frozen_list,
            energies=E_k,
            active_ids=active_ids,
            hamiltonian_weight=eff_hw,
            iterations=int(opt_iters),
            seconds=float(opt_seconds),
        )
        if smv_audit is not None:
            opt_audit["smv_warmup"] = smv_audit
    opt_seconds_actual = time.perf_counter() - t_opt0

    # 5. Construct S-orthonormal AO projection basis W(k) = C(k) U(k) & project H_eff, operators
    t_proj0 = time.perf_counter()
    W_k: list[np.ndarray] = []
    H_eff_k: list[np.ndarray] = []
    max_s_orth_err = 0.0
    max_h_proj_err = 0.0
    max_leakage = 0.0
    for ik in range(nk):
        Wk_raw = C_k[ik] @ U_opt[ik]
        Wk, orth_err = sparse_s_orthonormalize(Wk_raw, S_k_sp[ik])
        max_s_orth_err = max(max_s_orth_err, orth_err)
        W_k.append(Wk)

        # Direct sparse projection H_eff(k) = W(k)^dagger H_DeepH(k) W(k)
        HW = H_k_sp[ik] @ Wk
        Heff = Wk.conj().T @ HW
        Heff = 0.5 * (Heff + Heff.conj().T)
        H_eff_k.append(Heff)

        # Check consistency with U^dagger diag(E) U
        Heff_diag = U_opt[ik].conj().T @ (E_k[ik][:, None] * U_opt[ik])
        max_h_proj_err = max(max_h_proj_err, float(np.max(np.abs(Heff - Heff_diag))))

        if frozen_list[ik]:
            leak = sparse_subspace_projector_leakage(C_k[ik][:, frozen_list[ik]], Wk, S_k_sp[ik])
            max_leakage = max(max_leakage, leak)

    # Real-space effective Hamiltonian H_eff(R) on Wigner-Seitz supercell
    cells_ws, degs_ws, _ = compute_ws_cells(ir.lattice, mesh)
    R_ws = np.asarray(cells_ws, dtype=np.int64)
    deg_ws = np.asarray(degs_ws, dtype=np.float64)
    H_R_eff = _bloch_to_hr_blocks(H_eff_k, k_fracs, cells_ws)

    # Wannier centres (3, nw) strictly via sparse S-weighted AO populations
    centres = np.zeros((3, nw), dtype=np.float64)
    for ik in range(nk):
        Wk = W_k[ik]
        SWk = S_k_sp[ik] @ Wk
        wts = np.real(np.conj(Wk) * SWk)
        for m in range(nw):
            w_col = wts[:, m]
            denom = float(np.sum(w_col))
            scale = 1.0 / denom if abs(denom) > 1e-12 else 1.0 / float(Wk.shape[0])
            centres[:, m] += (ir.orbital_positions @ w_col) * scale
    centres /= float(nk)

    # Project optional exact AO position operator via spectral WS derivative (strictly sparse)
    r_R_eff: Optional[np.ndarray] = None
    pos_mode = "missing"
    if ir.R_pos is not None:
        n_ao = ir.n_ao
        W_arr = np.stack(W_k, axis=2)  # (n_ao, nw, nk)
        R_flt = R_ws.astype(np.float64)
        phase_inv = np.exp(-2j * np.pi * (k_fracs @ R_flt.T)) / float(nk)  # (nk, nr)
        W_R = W_arr.reshape(n_ao * nw, nk) @ phase_inv
        dW_spec = []
        for axis in range(3):
            R_a = R_flt @ ir.lattice[axis, :]
            phase_da = ((1j * R_a / deg_ws)[:, None]) * np.exp(2j * np.pi * (R_flt @ k_fracs.T))
            dW_spec.append((W_R @ phase_da).reshape(n_ao, nw, nk))
        conn_k = np.zeros((nk, 3, nw, nw), dtype=np.complex128)
        for ik in range(nk):
            Wk = W_k[ik]
            SWk = S_k_sp[ik] @ Wk
            for axis in range(3):
                rk = bloch_sparse(ir.R_pos[axis], k_fracs[ik], hermitian=False)
                grad_term = 1j * (SWk.conj().T @ dW_spec[axis][:, :, ik])
                A_raw = Wk.conj().T @ (rk.getH() @ Wk) + grad_term
                conn_k[ik, axis] = 0.5 * (A_raw + A_raw.conj().T)
        r_phases = np.exp(-2j * np.pi * (R_flt @ k_fracs.T)) / float(nk)  # (nr, nk)
        r_R_eff = np.einsum("rk,kaij->raij", r_phases, conn_k)
        pos_mode = "exact_continuum_ao"

    # Project optional spin operators strictly via sparse S-metric matvecs O_eff(k) = W^H O_AO(k) W
    spin_R_eff: Optional[np.ndarray] = None
    spin_op_mode = "missing"
    ao_spin = ir.spin_R
    if ao_spin is None and spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC, SpinMode.COLLINEAR):
        ao_spin, spin_op_mode_built, _ = build_ao_spin_operators(ir, spin_mode=spin_mode)
        if ao_spin is not None:
            spin_op_mode = spin_op_mode_built
    elif ao_spin is not None:
        spin_op_mode = "exact_ao_projected"
    if ao_spin is not None:
        spin_R_comps: list[np.ndarray] = []
        for comp in range(3):
            ok_list = []
            for ik in range(nk):
                ok_sp = bloch_sparse(ao_spin[comp], k_fracs[ik], hermitian=True)
                ok_w = W_k[ik].conj().T @ (ok_sp @ W_k[ik])
                ok_list.append(0.5 * (ok_w + ok_w.conj().T))
            spin_R_comps.append(_bloch_to_hr_blocks(ok_list, k_fracs, cells_ws))
        spin_R_eff = np.stack(spin_R_comps, axis=1)  # (nr, 3, nw, nw)

    omega_final, omega_i, omega_tilde, _, _ = per_orbital_spreads(K_pts, np.stack(U_opt, axis=2))

    model = WannierModel(
        num_wann=nw,
        lattice=ir.lattice.copy(),
        rlat=ir.rlat.copy(),
        R=R_ws,
        deg=deg_ws,
        H_R=H_R_eff,
        r_R=r_R_eff,
        spin_R=spin_R_eff,
        centres_cart=centres,
        fermi_energy_eV=ir.fermi_energy_eV,
        n_valence=None,
        spin_mode=spin_mode,
        dimension=dim,
        periodic_axes=tuple(periodic_axes),
        position_operator_mode=pos_mode,
        spin_operator_mode=spin_op_mode,
        provenance={
            "method": "deeph_native_sparse_reduction",
            "init_method": init_method,
            "optimize_mode": optimize_mode,
            "n_ao": int(ir.n_ao),
            "kmesh": list(mesh),
            "target_window_eV": [win_lo, win_hi],
            "source_format": ir.source_format,
        },
    )
    project_seconds = time.perf_counter() - t_proj0

    # 6. Independent off-grid band validation & speedup measurement
    offgrid_rms_meV: Optional[float] = None
    offgrid_max_meV: Optional[float] = None
    ao_eval_s: Optional[float] = None
    eff_eval_s: Optional[float] = None
    speedup_factor: Optional[float] = None

    if validate_offgrid:
        rng = np.random.default_rng(20261213)
        k_val = np.zeros((n_offgrid_k, 3), dtype=np.float64)
        for ax in range(3):
            if periodic_axes[ax]:
                # Deterministic off-grid shifts avoiding training grid multiples
                k_val[:, ax] = (rng.uniform(0.03, 0.97, size=n_offgrid_k) + 0.5 / mesh[ax]) % 1.0
        t_ao0 = time.perf_counter()
        e_ao_list = []
        for ik in range(n_offgrid_k):
            Hk = bloch_sparse(ir.H_R, k_val[ik], hermitian=True)
            Sk = bloch_sparse(ir.S_R, k_val[ik], hermitian=True)
            res = backend.solve_k(Hk, Sk, sigma_shift, nb_req, window=(win_lo, win_hi))
            e_ao_list.append(np.asarray(res.energies, dtype=np.float64))
        ao_eval_s = time.perf_counter() - t_ao0

        interp_eff = WannierInterpolator(model)
        t_eff0 = time.perf_counter()
        e_eff = interp_eff.solve_k(k_val, return_vectors=False)
        eff_eval_s = time.perf_counter() - t_eff0
        if benchmark_speedup and eff_eval_s > 0:
            speedup_factor = float(ao_eval_s / eff_eval_s)

        sq_errs: list[float] = []
        mx_err = 0.0
        for ik in range(n_offgrid_k):
            ea = e_ao_list[ik]
            ea_win = ea[(ea >= win_lo) & (ea <= win_hi)]
            if ea_win.size == 0:
                continue
            ew = e_eff[ik]
            delta = ea_win[:, None] - ew[None, :]
            ii, jj = match_states(delta, limit_meV=None)
            diffs = np.abs(ea_win[ii] - ew[jj]) * 1000.0
            if diffs.size:
                sq_errs.extend((diffs ** 2).tolist())
                mx_err = max(mx_err, float(np.max(diffs)))
        if sq_errs:
            offgrid_rms_meV = float(np.sqrt(np.mean(sq_errs)))
            offgrid_max_meV = float(mx_err)

    ao_nnz_total = int(sum(m.nnz for m in ir.H_R.values()))
    eff_nnz_total = int(np.count_nonzero(np.abs(H_R_eff) > 1e-12))

    audit = {
        "n_ao": int(ir.n_ao),
        "num_wann": nw,
        "num_band": int(nb_common),
        "dim_compression_ratio": float(ir.n_ao / nw),
        "matrix_compression_ratio": float((ir.n_ao / nw) ** 2),
        "ao_nnz_H": ao_nnz_total,
        "eff_nnz_H": eff_nnz_total,
        "nnz_compression_ratio": float(ao_nnz_total / max(1, eff_nnz_total)),
        "kmesh": list(mesh),
        "dimension": int(dim),
        "spin_mode": spin_mode.value,
        "backend": backend.name,
        "init_method": init_method,
        "optimize_mode": optimize_mode,
        "semicore_excluded_bands": int(semicore_excluded),
        "semicore_cutoff_eV": semicore_cutoff_eV,
        "used_isolated_manifold": bool(used_isolated_manifold),
        "target_window_eV": [win_lo, win_hi],
        "max_s_orthonormality_err": max_s_orth_err,
        "max_h_projection_consistency_eV": max_h_proj_err,
        "max_subspace_projector_leakage": max_leakage,
        "Omega": float(omega_final),
        "Omega_I": float(omega_i),
        "Omega_tilde": float(omega_tilde),
        "offgrid_k_count": int(n_offgrid_k) if validate_offgrid else 0,
        "offgrid_band_rms_meV": offgrid_rms_meV,
        "offgrid_band_max_meV": offgrid_max_meV,
        "position_operator_mode": pos_mode,
        "spin_operator_mode": spin_op_mode,
        "overlap_audit": ov_audit,
        "opt_audit": opt_audit,
        "timing_seconds": {
            "total": round(time.perf_counter() - t_start, 4),
            "solve_k": round(solve_seconds, 4),
            "init": round(init_seconds, 4),
            "overlaps": round(overlap_seconds, 4),
            "optimize": round(opt_seconds_actual, 4),
            "project": round(project_seconds, 4),
            "ao_offgrid_eval": round(ao_eval_s, 6) if ao_eval_s is not None else None,
            "eff_offgrid_eval": round(eff_eval_s, 6) if eff_eval_s is not None else None,
            "eval_speedup_factor": round(speedup_factor, 2) if speedup_factor is not None else None,
        },
    }

    return DeepHReductionResult(
        model=model,
        W_k=W_k,
        U_k=U_opt,
        E_k=E_k,
        C_k=C_k,
        k_fracs=k_fracs,
        kmesh=list(mesh),
        audit=audit,
    )
