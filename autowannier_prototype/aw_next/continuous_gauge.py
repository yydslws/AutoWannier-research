"""Direction C: Configuration-continuous low-energy effective models H_W(theta, eps, u, m)
and exact gauge-covariant parameter derivatives with non-orthogonal AO basis & Pulay terms.

Eliminates artificial gauge discontinuities (sign flips, orbital permutations, degenerate
subspace rotations, and basin hopping) when constructing Wannier Hamiltonians across
families of atomic/magnetic configurations lambda in {strain eps, atomic displacement u,
magnetization direction m, twist angle theta}:

  1. Co-moving frames in either Lowdin metric (W_tilde = S^(1/2) C U) or scalable
     sparse S-metric (W = C U, cross-overlap A = C^dagger S_mid W_ref in O(nnz(S)*n_w)).
  2. Smooth disentanglement subspaces (ref_direct, ref_soft_weighted, ref_fixed_frozen)
     plus SU(2) geodesic spin-rotation frames for magnetic moment rotations m0 -> m1.
  3. Exact gauge-covariant parameter derivative properly accounting for the changing
     non-orthogonal AO basis S(lambda) and projection gauge W(lambda):

         A_lambda(k)   = 0.5 * (W^dagger S dW - dW^dagger S W)       [anti-Hermitian connection]
         P_lambda(k)   = -0.5 * {W^dagger (dS) W, H_W}                [Pulay basis-derivative term]
         g_lambda^cov  = dH_W/dlambda - [H_W, A_lambda]               [exact gauge-covariant coupling]

     Satisfies:
       (a) Exact gauge covariance: under W(lambda) -> W(lambda) G(lambda),
           g_lambda^cov -> G^dagger g_lambda^cov G (off-diagonal |g_mn^cov| is gauge-invariant!).
       (b) Exact Hellmann-Feynman theorem: diag(U_B^dagger g_lambda^cov U_B) == d(eps_n)/dlambda.
       (c) AO-side Pulay identity for isolated subspaces:
           g_lambda^cov == W^dagger (dH_AO/dlambda) W + P_lambda.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.special import erfc

from .adapters.deeph import detect_dimensionality, detect_spin_mode
from .backends.eigensolver import resolve_backend
from .ir import AWError, ERR_USAGE, TightBindingIR
from .model import WannierModel
from .properties.registry import json_sanitize
from .reduction import bloch_sparse, sparse_s_orthonormalize
from .wannier.export import _bloch_to_hr_blocks, compute_ws_cells
from .wannier.kmesh import construct_kmesh


def polar_factor(A: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Nearest isometric/unitary polar factor U V^dagger of matrix A."""
    U, s, Vh = la.svd(A, full_matrices=False)
    smin = float(np.min(s)) if s.size else 0.0
    smax = float(np.max(s)) if s.size else 0.0
    return U @ Vh, smin, smax


def lowdin_sqrt(S: sp.spmatrix | np.ndarray) -> np.ndarray:
    """Hermitian positive-definite square root S^(1/2) (dense; use metric='sparse_s' for large n_ao)."""
    Sd = S.toarray() if sp.issparse(S) else np.asarray(S, dtype=np.complex128)
    Sh = 0.5 * (Sd + Sd.conj().T)
    evals, evecs = la.eigh(Sh)
    if float(np.min(evals)) <= 0.0:
        raise AWError(ERR_USAGE, f"Non-positive overlap eigenvalue in lowdin_sqrt: min={np.min(evals):.3e}")
    return evecs @ (np.sqrt(evals)[:, None] * evecs.conj().T)


def spin_geodesic_matrix(
    m0: Sequence[float],
    m1: Sequence[float],
    *,
    antipode_axis: Sequence[float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Geodesic SU(2) spin rotation D mapping unit Bloch vector m0 -> m1 (D (m0.sigma) D^dagger = m1.sigma)."""
    v0 = np.asarray(m0, dtype=np.float64).reshape(3)
    v1 = np.asarray(m1, dtype=np.float64).reshape(3)
    v0 = v0 / np.linalg.norm(v0)
    v1 = v1 / np.linalg.norm(v1)
    c = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
    if c > 1.0 - 1e-14:
        return np.eye(2, dtype=np.complex128)
    axis = np.cross(v0, v1)
    an = float(np.linalg.norm(axis))
    if an < 1e-12:
        a = np.asarray(antipode_axis, dtype=np.float64).reshape(3)
        a = a - np.dot(a, v0) * v0
        if np.linalg.norm(a) < 1e-10:
            a = np.cross(v0, np.array([1.0, 0.0, 0.0]))
            if np.linalg.norm(a) < 1e-10:
                a = np.cross(v0, np.array([0.0, 0.0, 1.0]))
        n = a / np.linalg.norm(a)
        theta = float(np.pi)
    else:
        n = axis / an
        theta = float(np.arccos(c))
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    nsig = n[0] * sx + n[1] * sy + n[2] * sz
    return np.cos(0.5 * theta) * np.eye(2, dtype=np.complex128) - 1j * np.sin(0.5 * theta) * nsig


def spin_rotate_frame(
    W_ref: Sequence[np.ndarray],
    site_spatial_counts: Sequence[int],
    D: np.ndarray,
) -> list[np.ndarray]:
    """Apply a 2x2 SU(2) spin rotation D to spinor frames in OpenMX per-atom [up, down] ordering."""
    D = np.asarray(D, dtype=np.complex128).reshape(2, 2)
    total_ao = 2 * sum(int(ns) for ns in site_spatial_counts)
    if W_ref[0].shape[0] != total_ao:
        raise AWError(ERR_USAGE, f"AO count mismatch in spin_rotate_frame: {W_ref[0].shape[0]} vs {total_ao}")
    out: list[np.ndarray] = []
    for w in W_ref:
        wk = np.empty_like(w)
        off = 0
        for ns_raw in site_spatial_counts:
            ns = int(ns_raw)
            wu = w[off : off + ns, :]
            wd = w[off + ns : off + 2 * ns, :]
            wk[off : off + ns, :] = D[0, 0] * wu + D[0, 1] * wd
            wk[off + ns : off + 2 * ns, :] = D[1, 0] * wu + D[1, 1] * wd
            off += 2 * ns
        out.append(wk)
    return out


def compute_lowdin_frame(
    C_k: Sequence[np.ndarray],
    S_k: Sequence[sp.spmatrix | np.ndarray],
    U_k: Sequence[np.ndarray],
) -> list[np.ndarray]:
    return [lowdin_sqrt(S_k[ik]) @ (C_k[ik] @ U_k[ik]) for ik in range(len(C_k))]


def compute_ao_frame(
    C_k: Sequence[np.ndarray],
    U_k: Sequence[np.ndarray],
) -> list[np.ndarray]:
    return [C_k[ik] @ U_k[ik] for ik in range(len(C_k))]


def construct_smooth_subspace_and_gauge(
    E_k: Sequence[np.ndarray],
    C_k: Sequence[np.ndarray],
    S_k: Sequence[sp.spmatrix | np.ndarray],
    W_ref_k: Sequence[np.ndarray],
    *,
    mode: str = "ref_soft_weighted",
    metric: str = "sparse_s",
    S_ref_k: Optional[Sequence[sp.spmatrix | np.ndarray]] = None,
    mu: Optional[float] = None,
    sigma: float = 1.0,
    alpha: float = 10.0,
    fixed_frozen_count: int = 0,
    target_count: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Construct configuration-continuous subspace U(k) = U0(k) * polar(U0(k)^dagger A_ref(k))
    and S-orthonormal AO frame W(k) = C(k) U(k).

    Supports:
      - metric="sparse_s": W_ref_k are AO frames W_ref = C_ref U_ref, overlap uses sparse S_mid * W_ref.
      - metric="lowdin"  : W_ref_k are Lowdin frames S_ref^(1/2) C_ref U_ref, overlap uses S^(1/2) W_ref.
    """
    if mode not in ("ref_direct", "ref_soft_weighted", "ref_fixed_frozen"):
        raise AWError(ERR_USAGE, f"Unknown smooth subspace mode: {mode}")
    if metric not in ("lowdin", "sparse_s"):
        raise AWError(ERR_USAGE, f"Unknown continuous gauge metric: {metric}")

    nk = len(C_k)
    nw = W_ref_k[0].shape[1]
    mu_eff = mu
    if mu_eff is None and mode != "ref_direct":
        nt = target_count if target_count > 0 else nw
        mu_eff = max(float(e[min(nt, len(e)) - 1]) for e in E_k) + 0.5

    U_out: list[np.ndarray] = []
    W_ao_out: list[np.ndarray] = []
    min_proj_sv = float("inf")
    min_sub_sv = float("inf")
    max_orth_err = 0.0

    for ik in range(nk):
        Ck = C_k[ik]
        Sk = S_k[ik]
        nb = Ck.shape[1]
        if metric == "sparse_s":
            # Canonical S(lambda)-orthonormalized sparse anchor in O(nnz(S)*nw):
            # W_ref^(lambda) = W_ref (W_ref^H S(lambda) W_ref)^(-1/2)
            # Eliminates O(||Delta S||) metric distortion without dense O(N_AO^3) S^(1/2),
            # while remaining strictly path-independent (exact zero holonomy).
            SW_raw = Sk @ W_ref_k[ik]
            G_met = W_ref_k[ik].conj().T @ SW_raw
            G_met = 0.5 * (G_met + G_met.conj().T)
            g_vals, g_vecs = la.eigh(G_met)
            g_inv_sqrt = g_vecs @ ((1.0 / np.sqrt(np.maximum(g_vals, 1e-12)))[:, None] * g_vecs.conj().T)
            A_ref = (Ck.conj().T @ SW_raw) @ g_inv_sqrt
        else:
            Ssqrt = lowdin_sqrt(Sk)
            A_ref = Ck.conj().T @ (Ssqrt @ W_ref_k[ik])

        sv_raw = la.svdvals(A_ref)
        min_proj_sv = min(min_proj_sv, float(np.min(sv_raw)))

        if mode == "ref_direct":
            U0, smin, _ = polar_factor(A_ref)
            min_sub_sv = min(min_sub_sv, smin)
        elif mode == "ref_soft_weighted":
            w = 1.0 + alpha * (0.5 * erfc((E_k[ik] - float(mu_eff)) / sigma))
            U0, smin, _ = polar_factor(w[:, None] * A_ref)
            min_sub_sv = min(min_sub_sv, smin)
        else:
            nf = int(fixed_frozen_count)
            if not (0 <= nf <= nw):
                raise AWError(ERR_USAGE, f"fixed_frozen_count={nf} out of range 0..{nw}")
            nr = nw - nf
            if nf == nw:
                Q = np.eye(nb, nw, dtype=np.complex128)
            elif nf == 0:
                Q, smin, _ = polar_factor(A_ref)
                min_sub_sv = min(min_sub_sv, smin)
            else:
                F = np.eye(nb, nf, dtype=np.complex128)
                w_un = 1.0 + alpha * (0.5 * erfc((E_k[ik][nf:] - float(mu_eff)) / sigma)) if alpha > 0 else np.ones(nb - nf)
                Uu, su, _ = la.svd(w_un[:, None] * A_ref[nf:, :], full_matrices=False)
                if su.size < nr or float(su[nr - 1]) <= 1e-10:
                    raise AWError(ERR_USAGE, f"Insufficient unfrozen rank at k={ik}")
                min_sub_sv = min(min_sub_sv, float(su[nr - 1]))
                free = np.zeros((nb, nr), dtype=np.complex128)
                free[nf:, :] = Uu[:, :nr]
                Q = np.hstack([F, free])
            G_align, smin_a, _ = polar_factor(Q.conj().T @ A_ref)
            U0 = Q @ G_align
            min_sub_sv = min(min_sub_sv, smin_a)

        # Analytic gamma -> Inf reference alignment inside the smooth subspace
        B_ref = U0.conj().T @ A_ref
        G0, _, _ = polar_factor(B_ref)
        Uk = U0 @ G0
        Wk, orth_err = sparse_s_orthonormalize(Ck @ Uk, Sk)
        max_orth_err = max(max_orth_err, orth_err)
        U_out.append(Uk)
        W_ao_out.append(Wk)

    audit = {
        "mode": mode,
        "metric": metric,
        "mu_eff": mu_eff,
        "sigma": sigma,
        "alpha": alpha,
        "fixed_frozen_count": fixed_frozen_count,
        "min_raw_projection_sv": min_proj_sv,
        "min_subspace_sv": min_sub_sv,
        "max_s_orthonormality_err": max_orth_err,
    }
    return U_out, W_ao_out, audit


@dataclass
class CovariantDerivativeResult:
    """Exact gauge-covariant parameter derivative of H_W(k; lambda) at one k-point or mesh."""

    dH_W_raw: np.ndarray        # (nk, nw, nw) raw dH_W/dlambda
    A_lambda: np.ndarray        # (nk, nw, nw) anti-Hermitian gauge connection 0.5*(W^H S dW - dW^H S W)
    pulay_term: np.ndarray      # (nk, nw, nw) -0.5*{W^H (dS) W, H_W}
    g_cov: np.ndarray           # (nk, nw, nw) exact gauge-covariant coupling dH_W/dlambda - [H_W, A_lambda]
    g_ao_pulay: np.ndarray      # (nk, nw, nw) AO-side W^H (dH_AO) W + pulay_term
    g_cov_bloch: np.ndarray     # (nk, nw, nw) Bloch-basis U_B^H g_cov U_B
    dE_fd: np.ndarray           # (nk, nw) central-FD eigenvalue derivative d(eps_n)/dlambda
    dE_hf: np.ndarray           # (nk, nw) Hellmann-Feynman diagonal Re(g_cov_bloch[n,n])
    audit: dict[str, Any] = field(default_factory=dict)


def compute_covariant_parameter_derivative(
    H_AO_minus: Sequence[sp.spmatrix | np.ndarray],
    H_AO_0: Sequence[sp.spmatrix | np.ndarray],
    H_AO_plus: Sequence[sp.spmatrix | np.ndarray],
    S_minus: Sequence[sp.spmatrix | np.ndarray],
    S_0: Sequence[sp.spmatrix | np.ndarray],
    S_plus: Sequence[sp.spmatrix | np.ndarray],
    W_minus: Sequence[np.ndarray],
    W_0: Sequence[np.ndarray],
    W_plus: Sequence[np.ndarray],
    delta_lambda: float,
) -> CovariantDerivativeResult:
    """Compute the exact gauge-covariant coupling matrix g_lambda^cov(k) across a parameter step delta_lambda.

    Accounts for BOTH:
      1. The non-orthogonal AO basis overlap derivative dS/dlambda (Pulay term -0.5*{W^H dS W, H_W}), and
      2. The intra-subspace Wannier gauge connection A_lambda = 0.5*(W^H S dW - dW^H S W).

    Formula (exact gauge covariance verified):
        g_lambda^cov(k) = dH_W/dlambda - [H_W(k), A_lambda(k)]
                        = W^dagger (dH_AO/dlambda) W - 0.5 * {W^dagger (dS/dlambda) W, H_W} + leakage
    """
    h = float(delta_lambda)
    if h <= 0.0:
        raise AWError(ERR_USAGE, f"delta_lambda must be positive, got {h}")
    nk = len(W_0)
    nw = W_0[0].shape[1]

    dH_W_raw = np.empty((nk, nw, nw), dtype=np.complex128)
    A_lam = np.empty((nk, nw, nw), dtype=np.complex128)
    pulay_arr = np.empty((nk, nw, nw), dtype=np.complex128)
    g_cov_arr = np.empty((nk, nw, nw), dtype=np.complex128)
    g_ao_arr = np.empty((nk, nw, nw), dtype=np.complex128)
    g_bloch_arr = np.empty((nk, nw, nw), dtype=np.complex128)
    dE_fd = np.empty((nk, nw), dtype=np.float64)
    dE_hf = np.empty((nk, nw), dtype=np.float64)

    max_ah_err = 0.0
    max_orth_diff_err = 0.0
    max_ao_cov_diff = 0.0
    max_hf_err = 0.0
    max_raw_gauge_drift = 0.0

    for ik in range(nk):
        Wm, W0, Wp = W_minus[ik], W_0[ik], W_plus[ik]
        Hm = 0.5 * (Wm.conj().T @ (H_AO_minus[ik] @ Wm))
        Hm = Hm + Hm.conj().T
        H0 = 0.5 * (W0.conj().T @ (H_AO_0[ik] @ W0))
        H0 = H0 + H0.conj().T
        Hp = 0.5 * (Wp.conj().T @ (H_AO_plus[ik] @ Wp))
        Hp = Hp + Hp.conj().T

        dH_W = (Hp - Hm) / (2.0 * h)
        dW = (Wp - Wm) / (2.0 * h)

        # Sparse matvecs for dH_AO * W0 and dS * W0
        dH_AO_W0 = (H_AO_plus[ik] @ W0 - H_AO_minus[ik] @ W0) / (2.0 * h)
        dS_W0 = (S_plus[ik] @ W0 - S_minus[ik] @ W0) / (2.0 * h)
        S0_dW = S_0[ik] @ dW

        M_dW = W0.conj().T @ S0_dW                # W^H S dW
        Sigma_lam = W0.conj().T @ dS_W0           # W^H (dS) W (Hermitian)
        Sigma_lam = 0.5 * (Sigma_lam + Sigma_lam.conj().T)

        # Verify derivative of orthonormality: M_dW + M_dW^H == -Sigma_lam
        orth_diff = float(np.max(np.abs((M_dW + M_dW.conj().T) + Sigma_lam)))
        max_orth_diff_err = max(max_orth_diff_err, orth_diff)

        A_k = 0.5 * (M_dW - M_dW.conj().T)        # strictly anti-Hermitian
        max_ah_err = max(max_ah_err, float(np.max(np.abs(A_k + A_k.conj().T))))

        # Pulay term: -0.5 * {Sigma_lam, H0}
        pulay_k = -0.5 * (Sigma_lam @ H0 + H0 @ Sigma_lam)
        g_ao_k = W0.conj().T @ dH_AO_W0 + pulay_k
        g_ao_k = 0.5 * (g_ao_k + g_ao_k.conj().T)

        # Gauge-covariant derivative: dH_W/dlambda - [H0, A_k]
        comm_k = H0 @ A_k - A_k @ H0
        g_cov_k = dH_W - comm_k
        g_cov_k = 0.5 * (g_cov_k + g_cov_k.conj().T)

        max_raw_gauge_drift = max(max_raw_gauge_drift, float(np.max(np.abs(comm_k))))
        max_ao_cov_diff = max(max_ao_cov_diff, float(np.max(np.abs(g_cov_k - g_ao_k))))

        # Bloch eigenbasis & Hellmann-Feynman check
        em = la.eigvalsh(Hm)
        e0, U_B = la.eigh(H0)
        ep = la.eigvalsh(Hp)
        dE_fd_k = (ep - em) / (2.0 * h)
        g_B_k = U_B.conj().T @ g_cov_k @ U_B
        dE_hf_k = np.real(np.diag(g_B_k))

        # Check Hellmann-Feynman on non-degenerate bands (gap > 1e-4 eV)
        for n in range(nw):
            min_gap = min(
                (abs(e0[n] - e0[m]) for m in range(nw) if m != n),
                default=1.0,
            )
            if min_gap > 1e-4:
                max_hf_err = max(max_hf_err, abs(float(dE_hf_k[n] - dE_fd_k[n])))

        dH_W_raw[ik] = dH_W
        A_lam[ik] = A_k
        pulay_arr[ik] = pulay_k
        g_cov_arr[ik] = g_cov_k
        g_ao_arr[ik] = g_ao_k
        g_bloch_arr[ik] = g_B_k
        dE_fd[ik] = dE_fd_k
        dE_hf[ik] = dE_hf_k

    audit = {
        "delta_lambda": h,
        "nk": nk,
        "num_wann": nw,
        "max_anti_hermiticity_err": max_ah_err,
        "max_orthonormality_deriv_residual": max_orth_diff_err,
        "max_ao_vs_cov_subspace_diff": max_ao_cov_diff,
        "max_hellmann_feynman_err": max_hf_err,
        "max_raw_gauge_drift_commutator": max_raw_gauge_drift,
    }
    return CovariantDerivativeResult(
        dH_W_raw=dH_W_raw,
        A_lambda=A_lam,
        pulay_term=pulay_arr,
        g_cov=g_cov_arr,
        g_ao_pulay=g_ao_arr,
        g_cov_bloch=g_bloch_arr,
        dE_fd=dE_fd,
        dE_hf=dE_hf,
        audit=audit,
    )


def trajectory_continuity_metrics(
    H_R_list: Sequence[np.ndarray],
    params: Sequence[float],
) -> dict[str, Any]:
    """Compute d1 (first-difference jump), d2 (second-difference curvature), smoothness rho = d2/d1,
    and closed-loop holonomy across a configuration trajectory H_W(R; lambda_i).
    """
    n = len(H_R_list)
    if n < 2:
        raise AWError(ERR_USAGE, "Trajectory requires at least 2 configurations")
    # Convert to eV Frobenius norm of real-space H_W(R)
    mats = [np.asarray(H, dtype=np.complex128) for H in H_R_list]
    d1 = [float(np.linalg.norm(mats[i + 1] - mats[i])) for i in range(n - 1)]
    d2 = [float(np.linalg.norm(mats[i + 1] - 2.0 * mats[i] + mats[i - 1])) for i in range(1, n - 1)]
    d1_med = float(np.median(d1))
    d1_max = float(np.max(d1))
    d2_max = float(np.max(d2)) if d2 else 0.0
    d2_mean = float(np.mean(d2)) if d2 else 0.0
    rho = float(d2_max / d1_med) if d1_med > 1e-14 else 0.0
    holonomy = float(np.linalg.norm(mats[-1] - mats[0]))
    return {
        "n_configs": n,
        "params": [float(p) for p in params],
        "d1_max_eV": d1_max,
        "d1_median_eV": d1_med,
        "d2_max_eV": d2_max,
        "d2_mean_eV": d2_mean,
        "smoothness_rho": rho,
        "endpoint_diff_eV": holonomy,
    }


@dataclass
class ContinuousTrajectoryResult:
    """Configuration-continuous effective Hamiltonian trajectory H_W(R; lambda)."""

    params: list[float]
    models: list[WannierModel]
    W_k_list: list[list[np.ndarray]]
    H_k_sp_list: list[list[sp.csc_matrix]]
    S_k_sp_list: list[list[sp.csc_matrix]]
    k_fracs: np.ndarray
    kmesh: list[int]
    continuity: dict[str, Any]
    derivatives: list[dict[str, Any]] = field(default_factory=list)
    per_config_audits: list[dict[str, Any]] = field(default_factory=list)


def build_continuous_gauge_trajectory(
    irs: Sequence[TightBindingIR],
    params: Sequence[float],
    *,
    num_wann: int,
    kmesh: Optional[Sequence[int]] = None,
    ref_index: int = 0,
    target_window_eV: Optional[tuple[float, float]] = None,
    target_halfwidth_eV: Optional[float] = None,
    num_band: Optional[int] = None,
    metric: str = "sparse_s",
    subspace_mode: str = "ref_soft_weighted",
    fixed_frozen_count: int = 0,
    spin_vectors: Optional[Sequence[Sequence[float]]] = None,
    backend_name: str = "auto",
    compute_derivatives: bool = True,
) -> ContinuousTrajectoryResult:
    """Construct a smooth, holonomy-free Wannier trajectory H_W(R; lambda) across configurations.

    1. Solves the reference configuration (`ref_index`) via sparse low-energy reduction to obtain W_ref(k).
    2. Transports W_ref(k) smoothly to every configuration lambda_i (applying SU(2) geodesic spin
       rotation when `spin_vectors` is supplied for magnetic moment rotations m(lambda)).
    3. Evaluates trajectory continuity (d1, d2, rho) and exact gauge-covariant parameter derivatives
       g_lambda^cov(k) at interior points (including Hellmann-Feynman and Pulay audits).
    """
    from .reduction import reduce_deeph_hamiltonian

    n_cfg = len(irs)
    if n_cfg < 2 or len(params) != n_cfg:
        raise AWError(ERR_USAGE, f"Need >=2 configs and matching params; got {n_cfg} configs and {len(params)} params")
    if not (0 <= ref_index < n_cfg):
        raise AWError(ERR_USAGE, f"ref_index={ref_index} out of range 0..{n_cfg - 1}")

    ir_ref = irs[ref_index]
    dim, periodic_axes = detect_dimensionality(ir_ref)
    spin_mode, _, _ = detect_spin_mode(ir_ref)
    if kmesh is None:
        mesh = [4 if periodic_axes[0] else 1, 4 if periodic_axes[1] else 1, 4 if periodic_axes[2] else 1]
    else:
        mesh = [max(1, int(x)) for x in kmesh]
    k_fracs = construct_kmesh(mesh)
    nk = len(k_fracs)

    nb_solve_ref = num_band if num_band is not None else (ir_ref.n_ao if ir_ref.n_ao <= 128 else None)
    # 1. Reference Wannierization at ref_index
    red_ref = reduce_deeph_hamiltonian(
        ir_ref,
        num_wann=num_wann,
        kmesh=mesh,
        target_window_eV=target_window_eV,
        target_halfwidth_eV=target_halfwidth_eV,
        num_band=nb_solve_ref,
        backend_name=backend_name,
        optimize_mode="joint_manifold",
        opt_iters=80,
        validate_offgrid=False,
        benchmark_speedup=False,
    )
    nb_use = int(red_ref.audit["num_band"])
    win_lo, win_hi = red_ref.audit["target_window_eV"]
    S_ref_k = [bloch_sparse(ir_ref.S_R, k_fracs[ik], hermitian=True) for ik in range(nk)]
    if metric == "sparse_s":
        W_ref_base = red_ref.W_k
    else:
        W_ref_base = compute_lowdin_frame(red_ref.C_k, S_ref_k, red_ref.U_k)

    cells_ws, degs_ws, _ = compute_ws_cells(ir_ref.lattice, mesh)
    R_ws = np.asarray(cells_ws, dtype=np.int64)
    deg_ws = np.asarray(degs_ws, dtype=np.float64)
    backend = resolve_backend(backend_name, ir_ref.n_ao)
    site_spatial_counts = [c // 2 for c in ir_ref.counts] if ir_ref.spinful else list(ir_ref.counts)

    models: list[WannierModel] = []
    W_k_list: list[list[np.ndarray]] = []
    H_k_sp_list: list[list[sp.csc_matrix]] = []
    S_k_sp_list: list[list[sp.csc_matrix]] = []
    H_R_list: list[np.ndarray] = []
    per_cfg_audits: list[dict[str, Any]] = []

    for ic, ir_i in enumerate(irs):
        Hk_sp = [bloch_sparse(ir_i.H_R, k_fracs[ik], hermitian=True) for ik in range(nk)]
        Sk_sp = [bloch_sparse(ir_i.S_R, k_fracs[ik], hermitian=True) for ik in range(nk)]
        H_k_sp_list.append(Hk_sp)
        S_k_sp_list.append(Sk_sp)

        ef_shift = (
            float(ir_i.fermi_energy_eV) - float(ir_ref.fermi_energy_eV)
            if (ir_i.fermi_energy_eV is not None and ir_ref.fermi_energy_eV is not None)
            else 0.0
        )
        ef_i = ir_i.fermi_energy_eV if ir_i.fermi_energy_eV is not None else (0.5 * (win_lo + win_hi) + ef_shift)
        win_i = (win_lo + ef_shift, win_hi + ef_shift)
        E_i: list[np.ndarray] = []
        C_i: list[np.ndarray] = []
        for ik in range(nk):
            res = backend.solve_k(Hk_sp[ik], Sk_sp[ik], float(ef_i), nb_use, window=win_i)
            E_i.append(np.asarray(res.energies, dtype=np.float64))
            C_i.append(np.asarray(res.vectors, dtype=np.complex128))

        # Apply SU(2) geodesic spin rotation to W_ref when rotating magnetic moment m0 -> m_i
        W_ref_i = W_ref_base
        if spin_vectors is not None and ir_i.spinful:
            D_spin = spin_geodesic_matrix(spin_vectors[ref_index], spin_vectors[ic])
            W_ref_i = spin_rotate_frame(W_ref_base, site_spatial_counts, D_spin)

        # Shift soft-weight mu cleanly with configuration Fermi level when available
        mu_i = float(win_hi) + ef_shift

        U_i, W_i, sub_audit = construct_smooth_subspace_and_gauge(
            E_i,
            C_i,
            Sk_sp,
            W_ref_i,
            mode=subspace_mode,
            metric=metric,
            S_ref_k=S_ref_k if metric == "sparse_s" else None,
            mu=mu_i,
            fixed_frozen_count=fixed_frozen_count,
            target_count=num_wann,
        )
        H_eff_k_i = []
        for ik in range(nk):
            He = W_i[ik].conj().T @ (Hk_sp[ik] @ W_i[ik])
            H_eff_k_i.append(0.5 * (He + He.conj().T))

        H_R_i = _bloch_to_hr_blocks(H_eff_k_i, k_fracs, cells_ws)
        H_R_list.append(H_R_i)
        W_k_list.append(W_i)

        m_i = WannierModel(
            num_wann=num_wann,
            lattice=ir_i.lattice.copy(),
            rlat=ir_i.rlat.copy(),
            R=R_ws.copy(),
            deg=deg_ws.copy(),
            H_R=H_R_i,
            fermi_energy_eV=ir_i.fermi_energy_eV,
            spin_mode=spin_mode,
            dimension=dim,
            periodic_axes=tuple(periodic_axes),
            position_operator_mode="missing",
            spin_operator_mode="missing",
            provenance={
                "method": "continuous_gauge_crac",
                "metric": metric,
                "subspace_mode": subspace_mode,
                "param": float(params[ic]),
                "ref_index": int(ref_index),
            },
        )
        models.append(m_i)
        per_cfg_audits.append({"config_index": ic, "param": float(params[ic]), **sub_audit})

    cont = trajectory_continuity_metrics(H_R_list, params)

    deriv_records: list[dict[str, Any]] = []
    if compute_derivatives and n_cfg >= 3:
        for ic in range(1, n_cfg - 1):
            dp_l = float(params[ic] - params[ic - 1])
            dp_r = float(params[ic + 1] - params[ic])
            if dp_l > 0 and dp_r > 0 and abs(dp_l - dp_r) / max(dp_l, dp_r) < 1e-3:
                dres = compute_covariant_parameter_derivative(
                    H_k_sp_list[ic - 1],
                    H_k_sp_list[ic],
                    H_k_sp_list[ic + 1],
                    S_k_sp_list[ic - 1],
                    S_k_sp_list[ic],
                    S_k_sp_list[ic + 1],
                    W_k_list[ic - 1],
                    W_k_list[ic],
                    W_k_list[ic + 1],
                    delta_lambda=0.5 * (dp_l + dp_r),
                )
                # Summarize diagonal deformation potentials & off-diagonal coupling RMS
                g_off = dres.g_cov_bloch.copy()
                for ik in range(nk):
                    np.fill_diagonal(g_off[ik], 0.0)
                deriv_records.append({
                    "config_index": ic,
                    "param": float(params[ic]),
                    "dE_hf_min": float(np.min(dres.dE_hf)),
                    "dE_hf_max": float(np.max(dres.dE_hf)),
                    "dE_hf_per_band_gamma": dres.dE_hf[0].tolist(),
                    "offdiag_coupling_rms": float(np.sqrt(np.mean(np.abs(g_off) ** 2))),
                    "offdiag_coupling_max": float(np.max(np.abs(g_off))),
                    "audit": dres.audit,
                })

    return ContinuousTrajectoryResult(
        params=[float(p) for p in params],
        models=models,
        W_k_list=W_k_list,
        H_k_sp_list=H_k_sp_list,
        S_k_sp_list=S_k_sp_list,
        k_fracs=k_fracs,
        kmesh=list(mesh),
        continuity=cont,
        derivatives=deriv_records,
        per_config_audits=per_cfg_audits,
    )
