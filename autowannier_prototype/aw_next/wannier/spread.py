"""Marzari-Vanderbilt spread functional (standard and log forms) and analytical Wirtinger gradients."""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.linalg as la

from ..ir import AWError, ERR_USAGE
from .kmesh import KPoint


def validate_spread_form(spread_form: str) -> str:
    if spread_form not in ("standard", "log"):
        raise AWError(ERR_USAGE, f"spread_form must be 'standard' or 'log', got {spread_form!r}")
    return spread_form


def compute_omega_i(kpoints: list[KPoint], U_arr: np.ndarray) -> float:
    """Compute gauge-invariant spread Omega_I."""
    nk = len(kpoints)
    nw = U_arr.shape[1]
    total = 0.0
    for ik, kp in enumerate(kpoints):
        Ui = U_arr[:, :, ik]
        for nb in kp.neighbors:
            N = Ui.conj().T @ nb.overlap @ U_arr[:, :, nb.k_index]
            total += nb.weight * (nw - float(np.sum(np.abs(N) ** 2))) / nk
    return float(total)


def per_orbital_spreads(
    kpoints: list[KPoint],
    U_arr: np.ndarray,
    *,
    spread_form: str = "standard",
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Return (omega_total, omega_i, omega_tilde, r_mean (3, nw), omega_per_orbital (nw,))."""
    validate_spread_form(spread_form)
    is_log = spread_form == "log"
    nk = len(kpoints)
    nw = U_arr.shape[1]
    inv_nk = 1.0 / nk

    r_sq_n = np.zeros(nw, dtype=np.float64)
    r_mean = np.zeros((3, nw), dtype=np.float64)

    for ik, kp in enumerate(kpoints):
        Ui = U_arr[:, :, ik]
        for nb in kp.neighbors:
            MU = nb.overlap @ U_arr[:, :, nb.k_index]
            N_diag = np.sum(np.conj(Ui) * MU, axis=0)
            phases = np.angle(N_diag)
            abs2_s = np.maximum(np.abs(N_diag) ** 2, 1e-30)
            radial = -np.log(abs2_s) if is_log else (1.0 - abs2_s)
            w_inv = nb.weight * inv_nk
            r_sq_n += w_inv * (radial + phases ** 2)
            r_mean -= w_inv * (nb.b_vector[:, None] * phases[None, :])

    r_mean_sq_n = np.sum(r_mean ** 2, axis=0)
    omega_n = r_sq_n - r_mean_sq_n
    omega_total = float(np.sum(omega_n))
    omega_i = compute_omega_i(kpoints, U_arr)
    omega_tilde = omega_total - omega_i
    return omega_total, omega_i, omega_tilde, r_mean, omega_n


def compute_spread_and_grad(
    kpoints: list[KPoint],
    U_arr: np.ndarray,
    *,
    spread_form: str = "standard",
    need_grad: bool = True,
    anchor_ref: Optional[np.ndarray] = None,
    anchor_gamma: float = 0.0,
) -> tuple[float, Optional[np.ndarray]]:
    """Evaluate Omega(U) and exact Euclidean Wirtinger gradient G (nb, nw, nk).

    G satisfies: dOmega = Re(sum_k trace(G_k^H dU_k)) + O(||dU||^2).
    """
    validate_spread_form(spread_form)
    is_log = spread_form == "log"
    nk = len(kpoints)
    nb, nw, _ = U_arr.shape
    inv_nk = 1.0 / nk

    nn = kpoints[0].n_neighbors
    r_mean = np.zeros((3, nw), dtype=np.float64)
    r_sq_mean = 0.0

    # Store per-edge quantities cleanly
    MU_cache = [[None] * nn for _ in range(nk)]
    N_diag = np.zeros((nw, nn, nk), dtype=np.complex128)
    phases = np.zeros((nw, nn, nk), dtype=np.float64)

    for ik, kp in enumerate(kpoints):
        Ui = U_arr[:, :, ik]
        for j, nei in enumerate(kp.neighbors):
            MU = nei.overlap @ U_arr[:, :, nei.k_index]
            MU_cache[ik][j] = MU
            nd = np.sum(np.conj(Ui) * MU, axis=0)
            ph = np.angle(nd)
            N_diag[:, j, ik] = nd
            phases[:, j, ik] = ph
            abs2_s = np.maximum(np.abs(nd) ** 2, 1e-30)
            radial = -np.log(abs2_s) if is_log else (1.0 - abs2_s)
            w_inv = nei.weight * inv_nk
            r_sq_mean += float(w_inv * np.sum(radial + ph ** 2))
            r_mean -= w_inv * (nei.b_vector[:, None] * ph[None, :])

    omega_val = float(r_sq_mean - np.sum(r_mean ** 2))
    use_anchor = anchor_ref is not None and anchor_gamma > 0.0
    if use_anchor:
        ov = float(np.sum(np.real(np.conj(anchor_ref) * U_arr)))
        omega_val += anchor_gamma * (2.0 * nw - 2.0 * inv_nk * ov)

    if not need_grad:
        return omega_val, None

    G = np.zeros_like(U_arr, dtype=np.complex128)
    scale = 2.0 * inv_nk
    for ik, kp in enumerate(kpoints):
        for j, nei in enumerate(kp.neighbors):
            k_i = nei.k_index
            w = nei.weight
            nd = N_diag[:, j, ik]
            ph = phases[:, j, ik]
            dot_rb = nei.b_vector @ r_mean  # shape (nw,)
            # Safe division when |nd| is tiny
            nd_safe = np.where(np.abs(nd) > 1e-15, nd, 1e-15 + 0j)
            if is_log:
                coeff = -w * (1.0 + 1j * (ph + dot_rb)) / nd_safe
            else:
                coeff = w * (-np.conj(nd) - 1j * (ph + dot_rb) / nd_safe)
            c_scaled = scale * coeff  # shape (nw,)
            MU = MU_cache[ik][j]
            G[:, :, ik] += MU * c_scaled[None, :]
            # Reverse contribution to k_i from M^H U_i
            Mdag_Ui = nei.overlap.conj().T @ U_arr[:, :, ik]
            G[:, :, k_i] += Mdag_Ui * np.conj(c_scaled)[None, :]

    if use_anchor:
        G += (-2.0 * anchor_gamma * inv_nk) * anchor_ref

    return omega_val, G


def compute_hamiltonian_smoothness_and_grad(
    kpoints: list[KPoint],
    U_arr: np.ndarray,
    energies: list[np.ndarray],
    *,
    scale_eV: float = 1.0,
    need_grad: bool = True,
) -> tuple[float, Optional[np.ndarray]]:
    """Compute dimensionless real-space Hamiltonian smoothness J_H(U) and exact Wirtinger gradient.

    J_H(U) = (1 / (E_scale^2 * nk)) * sum_{k, b} w_b || H_W(k) - H_W(k+b) ||_F^2,
    where H_W(k) = U_k^H diag(E_k) U_k. In real space this penalizes sum_R |R|^2 ||H_W(R)||_F^2,
    directly suppressing Fourier interpolation ringing and artificial distant-energy band mixing.

    G satisfies: dJ_H = Re(sum_k trace(G_k^H dU_k)) + O(||dU||^2).
    """
    nk = len(kpoints)
    if nk == 0 or not kpoints[0].neighbors:
        return 0.0, (np.zeros_like(U_arr, dtype=np.complex128) if need_grad else None)
    inv_nk = 1.0 / float(nk)
    inv_e2 = 1.0 / (max(1.0, float(scale_eV)) ** 2)

    EU = [energies[ik][:, None] * U_arr[:, :, ik] for ik in range(nk)]
    H = []
    for ik in range(nk):
        hk = U_arr[:, :, ik].conj().T @ EU[ik]
        H.append(0.5 * (hk + hk.conj().T))

    D = [np.zeros_like(H[0]) for _ in range(nk)] if need_grad else None
    val = 0.0
    for ik, kp in enumerate(kpoints):
        hk = H[ik]
        for nei in kp.neighbors:
            jk = nei.k_index
            w = nei.weight
            diff = hk - H[jk]
            val += w * float(np.sum(np.abs(diff) ** 2))
            if D is not None:
                c = 2.0 * w * inv_nk * inv_e2
                D[ik] += c * diff
                D[jk] -= c * diff

    val *= inv_nk * inv_e2
    if not need_grad:
        return float(val), None

    assert D is not None
    G = np.zeros_like(U_arr, dtype=np.complex128)
    for ik in range(nk):
        Dk = 0.5 * (D[ik] + D[ik].conj().T)
        G[:, :, ik] = 2.0 * (EU[ik] @ Dk)
    return float(val), G


def project_stiefel_tangent(G: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Project Euclidean gradient G (nb, nw, nk) onto the product Stiefel tangent space at X."""
    G_tan = np.empty_like(G)
    for ik in range(X.shape[2]):
        Xk = X[:, :, ik]
        Gk = G[:, :, ik]
        A = Xk.conj().T @ Gk
        S = 0.5 * (A + A.conj().T)
        G_tan[:, :, ik] = Gk - Xk @ S
    return G_tan


def retract_stiefel(X: np.ndarray) -> np.ndarray:
    """Polar/Cholesky retraction onto the product Stiefel manifold."""
    X_out = np.empty_like(X)
    for ik in range(X.shape[2]):
        Xk = X[:, :, ik]
        u, _, vh = la.svd(Xk, full_matrices=False)
        X_out[:, :, ik] = u @ vh
    return X_out
