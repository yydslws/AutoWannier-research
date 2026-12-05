"""S2 probe: band + quantum-geometry fidelity of short-range models on dev8 x shell 1/2.

Evaluates atom-centered Löwdin-orthogonalized AO reference against:
  - B0-diag     : truncated B0 (orthogonal) with diagonal Wannier centers tau_W
  - B0-rfull    : truncated B0 with truncated off-diagonal position operator r_W(R)
  - B0-rfull+r2 : diagnostic (same as B0-rfull, adding truncated second moment B^W(R) to tr g)
  - D1-diag     : D1 (H_W, S_W) with diagonal orbital centers tau_D1 (Löwdin-orthogonalized)
  - D1-full     : D1 explicit AO wavefunctions (includes off-diagonal r and spread automatically)
  - C1o         : E4a direct orthogonal fit with borrowed B0 Wannier centers tau_W
  - C1n         : E4a direct non-orthogonal fit with borrowed B0 Wannier centers tau_W
  - C1o+r       : E4a C1o H(R) + borrowed B0 truncated off-diagonal r_W(R)
  - C1o+r+r2    : same as C1o+r, adding borrowed B0 truncated B^W(R) to tr g
  - C1n+r       : E4a C1n Löwdin-orthogonalized H_orth(k) + borrowed B0 truncated r_W(R)
  - C1n+r+r2    : same as C1n+r, adding borrowed B0 truncated B^W(R) to tr g

All diagonal-position models (AO-ref, B0-diag, D1-diag, C1o, C1n) and D1-full use the
exact same gauge-invariant finite-difference projector / Fukui plaquette algorithm.
B0-rfull uses the analytical Wang-Yates-Souza-Vanderbilt (PRB 74, 195118) Wannier
interpolation formulas (verified to agree with FD to <1e-4 when r_W is diagonal, and
untruncated B0-rfull verified against AO-ref).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.linalg import eigh, eigvalsh

from e4_direct import fourier
from r2_core import AO, Model, capacity, frame, matrices, rms, val_kpoints
from tools.evaluation import read_complex


DEV8 = ["BP", "GaN", "GaS", "InSe", "MoS2", "WS2", "graphene", "hBN"]
# BP is monolayer Boron Phosphide (B + P, hexagonal D3h, non-centrosymmetric), not black phosphorus!
NON_CENTRO = {"BP", "GaN", "GaS", "InSe", "MoS2", "WS2", "hBN"}
GAP_EXCL_EV = 0.05
FD_DK = 5e-5
DEG_TOL = 1e-4


def lowdin_mats(S):
    S = 0.5 * (S + S.conj().swapaxes(-1, -2))
    w, v = np.linalg.eigh(S)
    if np.min(w) <= 0:
        raise ValueError(f"Non-positive overlap eigenvalue: {np.min(w)}")
    if S.ndim == 2:
        sinv = (v * (w ** -0.5)) @ v.conj().T
        ssqrt = (v * (w ** 0.5)) @ v.conj().T
    else:
        vh = v.conj().swapaxes(-1, -2)
        sinv = (v * (w ** -0.5)[:, None, :]) @ vh
        ssqrt = (v * (w ** 0.5)[:, None, :]) @ vh
    return sinv, ssqrt


def get_tau_ao(ao):
    pos = np.loadtxt(ao.pre / "site_positions.dat")
    if pos.ndim == 1:
        pos = pos[:, None]
    assert pos.shape == (3, len(ao.counts)), f"Unexpected site_positions shape {pos.shape}"
    return np.repeat(pos.T, ao.counts, axis=0)


def compute_wannier_r_fft(c_r, r_grid, lat, tau_ao, mesh):
    """Exact non-periodic real-space cross-correlation via zero-padded 2D FFT.

    c_r: (nr, nao, nw) where |w_{m,0}> = sum_{R1,a} c_r(R1,a,m) |phi^{Lowdin}_{a,R1}>
    Returns:
      r_w : (nr, 3, nw, nw) = <w_{m,0}| r |w_{n,R}>
      r2_w: (nr, nw, nw)    = <w_{m,0}| x^2 + y^2 |w_{n,R}>
    """
    nx, ny, nz = mesh
    assert nz == 1
    nao, nw = c_r.shape[1], c_r.shape[2]
    c_2d = c_r.reshape(nx, ny, nao, nw)
    R_cart = (r_grid @ lat.T).reshape(nx, ny, 3)
    pos = R_cart[:, :, None, :] + tau_ao[None, None, :, :]
    pos2 = pos[:, :, :, 0] ** 2 + pos[:, :, :, 1] ** 2
    px, py = 2 * nx, 2 * ny
    C_f = np.fft.fft2(c_2d, s=(px, py), axes=(0, 1))
    rx = r_grid[:, 0]
    ry = r_grid[:, 1]

    def xcorr(D_2d):
        D_f = np.fft.fft2(D_2d, s=(px, py), axes=(0, 1))
        F = np.einsum("xyam,xyan->xymn", D_f.conj(), C_f)
        res = np.fft.ifft2(F, axes=(0, 1))
        return res[(-rx) % px, (-ry) % py]

    r_w = np.empty((len(r_grid), 3, nw, nw), dtype=complex)
    for d in range(3):
        r_w[:, d] = xcorr(pos[:, :, :, d:d + 1] * c_2d)
    r2_w = xcorr(pos2[:, :, :, None] * c_2d)
    return r_w, r2_w


def build_b0_position_operators(ao, tau_ao, base, mesh):
    """Build Wannier centers tau_w, full r_W(R), and r2_W(R) aligned with Model.r."""
    nx, ny, nz = mesh
    nk = nx * ny * nz
    ks = np.array(list(itertools.product(np.arange(nx) / nx, np.arange(ny) / ny, np.arange(nz) / nz)))
    r_grid = np.array(list(itertools.product(
        np.arange(nx) - nx // 2, np.arange(ny) - ny // 2, np.arange(nz) - nz // 2
    )))
    with h5py.File(base / "W_AO.h5", "r") as f:
        W_k = read_complex(f["W_AO"]).transpose(0, 2, 1)  # (nk, nao, nw)
    _, S_ao_g = matrices(ao, ks)
    _, s_sqrt_g = lowdin_mats(S_ao_g)
    U_k = s_sqrt_g @ W_k
    phase_inv = np.exp(2j * np.pi * r_grid @ ks.T) / nk
    c_r = np.einsum("rk,kan->ran", phase_inv, U_k)
    r_w_raw, r2_w_raw = compute_wannier_r_fft(c_r, r_grid, ao.lat, tau_ao, mesh)
    i0_raw = np.where((r_grid == 0).all(axis=1))[0][0]
    tau_w = np.real(np.stack([np.diag(r_w_raw[i0_raw, d]) for d in range(3)], axis=1))

    # Symmetrize boundary images identically to tools.evaluation.Model
    dims = (nx, ny, nz)
    r_w_list, r2_w_list = [], []
    for rv, rw, r2w in zip(r_grid, r_w_raw, r2_w_raw):
        images = list(itertools.product(*[
            [-v, v] if dims[d] > 1 and dims[d] % 2 == 0 and v == -dims[d] // 2 else [v]
            for d, v in enumerate(rv)
        ]))
        for _ in images:
            r_w_list.append(rw / len(images))
            r2_w_list.append(r2w / len(images))
    r_w_full = np.array(r_w_list)
    r2_w_full = np.array(r2_w_list)
    return tau_w, r_w_full, r2_w_full


def symmetrize_r_op(r_int, op):
    """Enforce op(-R) = op(R)^H on a symmetric set of lattice vectors r_int."""
    rmap = {tuple(rv): i for i, rv in enumerate(r_int)}
    out = np.empty_like(op)
    for i, rv in enumerate(r_int):
        j = rmap[tuple(-rv)]
        out[i] = 0.5 * (op[i] + op[j].conj().swapaxes(-1, -2))
    return out


def compute_d1_centers(ao, tau_ao, d1_r, d1_c, mesh):
    """Compute atom-centered expectation value tau_D1 of each non-orthogonal D1 orbital."""
    nx, ny, nz = mesh
    nk = nx * ny * nz
    ks = np.array(list(itertools.product(np.arange(nx) / nx, np.arange(ny) / ny, np.arange(nz) / nz)))
    r_grid = np.array(list(itertools.product(
        np.arange(nx) - nx // 2, np.arange(ny) - ny // 2, np.arange(nz) - nz // 2
    )))
    _, S_ao_g = matrices(ao, ks)
    W_d1 = frame(np.exp(2j * np.pi * ks @ d1_r.T), d1_c)  # (nk, nao, nw)
    _, s_sqrt_g = lowdin_mats(S_ao_g)
    U_k = s_sqrt_g @ W_d1
    phase_inv = np.exp(2j * np.pi * r_grid @ ks.T) / nk
    c_r = np.einsum("rk,kan->ran", phase_inv, U_k)
    R_cart = r_grid @ ao.lat.T
    prob = np.abs(c_r) ** 2
    pos_ra = R_cart[:, None, :] + tau_ao[None, :, :]
    norm = prob.sum(axis=(0, 1))
    tau_d1 = np.einsum("ran,rad->nd", prob, pos_ra) / norm[:, None]
    return tau_d1


def eval_tb_orth_eig(r_int, h_r, s_r, tau, k_frac, B):
    """TB-convention Löwdin-orthogonalized Hamiltonian eigenvalues & eigenvectors."""
    k_frac = np.atleast_2d(k_frac)
    phase_R = np.exp(2j * np.pi * k_frac @ r_int.T)
    H = fourier(phase_R, h_r)
    H = 0.5 * (H + H.conj().swapaxes(-1, -2))
    k_cart = k_frac @ B.T
    D = np.exp(1j * (k_cart @ tau.T))
    if s_r is not None:
        S = fourier(phase_R, s_r)
        S = 0.5 * (S + S.conj().swapaxes(-1, -2))
        sinv, _ = lowdin_mats(S)
        H = sinv @ H @ sinv
        H = 0.5 * (H + H.conj().swapaxes(-1, -2))
    H_orth = D.conj()[:, :, None] * H * D[:, None, :]
    H_orth = 0.5 * (H_orth + H_orth.conj().swapaxes(-1, -2))
    vals, vecs = np.linalg.eigh(H_orth)
    return vals, vecs


def make_ao_stencil_cache(ao, k_frac, B, dk=FD_DK):
    """Precompute (H_ao, S_ao, sinv_ao, ssqrt_ao) on the 9 FD stencil grids once per material."""
    dx = np.linalg.solve(B, np.array([dk, 0.0, 0.0]))
    dy = np.linalg.solve(B, np.array([0.0, dk, 0.0]))
    shifts = [
        np.zeros(3), dx, -dx, dy, -dy,
        -0.5 * dx - 0.5 * dy, 0.5 * dx - 0.5 * dy, 0.5 * dx + 0.5 * dy, -0.5 * dx + 0.5 * dy,
    ]
    cache = []
    for sh in shifts:
        ks = k_frac + sh
        H_ao, S_ao = matrices(ao, ks)
        H_ao = 0.5 * (H_ao + H_ao.conj().swapaxes(-1, -2))
        S_ao = 0.5 * (S_ao + S_ao.conj().swapaxes(-1, -2))
        sinv, ssqrt = lowdin_mats(S_ao)
        cache.append((ks, H_ao, S_ao, sinv, ssqrt))
    return cache


def eval_ao_from_cache(entry, tau_ao, B):
    ks, H_ao, _, sinv, _ = entry
    H_orth = sinv @ H_ao @ sinv
    H_orth = 0.5 * (H_orth + H_orth.conj().swapaxes(-1, -2))
    k_cart = ks @ B.T
    D = np.exp(1j * (k_cart @ tau_ao.T))
    H_tb = D.conj()[:, :, None] * H_orth * D[:, None, :]
    H_tb = 0.5 * (H_tb + H_tb.conj().swapaxes(-1, -2))
    return np.linalg.eigh(H_tb)


def eval_d1_diag_from_cache(entry, d1_r, d1_c, tau_d1, B):
    ks, H_ao, S_ao, _, _ = entry
    W = frame(np.exp(2j * np.pi * ks @ d1_r.T), d1_c)
    Wh = W.conj().swapaxes(-1, -2)
    Hw = Wh @ H_ao @ W
    Sw = Wh @ S_ao @ W
    Hw = 0.5 * (Hw + Hw.conj().swapaxes(-1, -2))
    Sw = 0.5 * (Sw + Sw.conj().swapaxes(-1, -2))
    sinv, _ = lowdin_mats(Sw)
    H_o = sinv @ Hw @ sinv
    H_o = 0.5 * (H_o + H_o.conj().swapaxes(-1, -2))
    k_cart = ks @ B.T
    D = np.exp(1j * (k_cart @ tau_d1.T))
    H_tb = D.conj()[:, :, None] * H_o * D[:, None, :]
    H_tb = 0.5 * (H_tb + H_tb.conj().swapaxes(-1, -2))
    return np.linalg.eigh(H_tb)


def eval_d1_full_from_cache(entry, tau_ao, d1_r, d1_c, B):
    ks, H_ao, S_ao, _, ssqrt = entry
    W = frame(np.exp(2j * np.pi * ks @ d1_r.T), d1_c)
    Wh = W.conj().swapaxes(-1, -2)
    Hw = Wh @ H_ao @ W
    Sw = Wh @ S_ao @ W
    Hw = 0.5 * (Hw + Hw.conj().swapaxes(-1, -2))
    Sw = 0.5 * (Sw + Sw.conj().swapaxes(-1, -2))
    sinv_w, _ = lowdin_mats(Sw)
    H_o = sinv_w @ Hw @ sinv_w
    H_o = 0.5 * (H_o + H_o.conj().swapaxes(-1, -2))
    vals, v_orth = np.linalg.eigh(H_o)
    # Generalized eigenvectors v_gen = S_w^{-1/2} v_orth, then u = D_ao^H S_ao^{1/2} W v_gen
    v_gen = sinv_w @ v_orth
    k_cart = ks @ B.T
    D_ao = np.exp(1j * (k_cart @ tau_ao.T))
    vecs = D_ao.conj()[:, :, None] * (ssqrt @ (W @ v_gen))
    return vals, vecs


def fd_observables_from_stencil(stencil_states, band_indices, occ_indices, vbm, cbm,
                                dk=FD_DK, deg_tol=DEG_TOL):
    """Gauge-invariant FD projector tr g, Fukui plaquette Omega_z, and projector |v_cv|^2."""
    (E0, U0), (_, Upx), (_, Umx), (_, Upy), (_, Umy), (_, U00), (_, U10), (_, U11), (_, U01) = stencil_states
    nk = len(E0)

    nb = len(band_indices)
    tr_g = np.zeros((nk, nb))
    omega = np.zeros((nk, nb))
    tr_g_occ = np.zeros(nk)
    omega_occ = np.zeros(nk)
    v2_cv = np.zeros(nk)

    def subspace_qgt(ik, grp):
        u0 = U0[ik][:, grp]
        upx = Upx[ik][:, grp]
        umx = Umx[ik][:, grp]
        upy = Upy[ik][:, grp]
        umy = Umy[ik][:, grp]
        dPx = (upx @ upx.conj().T - umx @ umx.conj().T) / (2 * dk)
        dPy = (upy @ upy.conj().T - umy @ umy.conj().T) / (2 * dk)
        g_tot = 0.5 * (np.sum(np.abs(dPx) ** 2) + np.sum(np.abs(dPy) ** 2))
        u00 = U00[ik][:, grp]
        u10 = U10[ik][:, grp]
        u11 = U11[ik][:, grp]
        u01 = U01[ik][:, grp]
        L = (np.linalg.det(u00.conj().T @ u10)
             * np.linalg.det(u10.conj().T @ u11)
             * np.linalg.det(u11.conj().T @ u01)
             * np.linalg.det(u01.conj().T @ u00))
        om_tot = -np.angle(L) / (dk ** 2)
        return g_tot, om_tot, dPx, dPy

    occ_arr = np.asarray(occ_indices, dtype=int)
    for ik in range(nk):
        # Occupied valence manifold (crossing-free gauge-invariant total)
        g_o, om_o, _, _ = subspace_qgt(ik, occ_arr)
        tr_g_occ[ik] = g_o
        omega_occ[ik] = om_o

        # Optical transition |v_cv|^2 via gauge-invariant projector identity:
        # |v_{cv,mu}|^2 = (E_c - E_v)^2 * ||P_c d_mu P_v||_F^2
        grp_v = np.where(np.abs(E0[ik] - E0[ik, vbm]) < deg_tol)[0]
        grp_c = np.where(np.abs(E0[ik] - E0[ik, cbm]) < deg_tol)[0]
        uv_px = Upx[ik][:, grp_v]; uv_mx = Umx[ik][:, grp_v]
        uv_py = Upy[ik][:, grp_v]; uv_my = Umy[ik][:, grp_v]
        dPv_x = (uv_px @ uv_px.conj().T - uv_mx @ uv_mx.conj().T) / (2 * dk)
        dPv_y = (uv_py @ uv_py.conj().T - uv_my @ uv_my.conj().T) / (2 * dk)
        uc0 = U0[ik][:, grp_c]
        # ||P_c dPv||_F^2 = ||uc0^H dPv||_F^2 (since uc0 has orthonormal columns)
        dE_cv = E0[ik, cbm] - E0[ik, vbm]
        # Divide by (deg_v * deg_c) only if we want per-pair; for non-deg (val_kpoints) deg=1
        v2_cv[ik] = (dE_cv ** 2) * (
            np.sum(np.abs(uc0.conj().T @ dPv_x) ** 2)
            + np.sum(np.abs(uc0.conj().T @ dPv_y) ** 2)
        )

        # Per-band observables
        for ib, b in enumerate(band_indices):
            grp = np.where(np.abs(E0[ik] - E0[ik, b]) < deg_tol)[0]
            deg = len(grp)
            g_b, om_b, _, _ = subspace_qgt(ik, grp)
            tr_g[ik, ib] = g_b / deg
            omega[ik, ib] = om_b / deg

    return E0, tr_g, omega, tr_g_occ, omega_occ, v2_cv


def fd_observables(eval_states_fn, k_frac, B, band_indices, occ_indices, vbm, cbm,
                   dk=FD_DK, deg_tol=DEG_TOL):
    dx = np.linalg.solve(B, np.array([dk, 0.0, 0.0]))
    dy = np.linalg.solve(B, np.array([0.0, dk, 0.0]))
    shifts = [
        np.zeros(3), dx, -dx, dy, -dy,
        -0.5 * dx - 0.5 * dy, 0.5 * dx - 0.5 * dy, 0.5 * dx + 0.5 * dy, -0.5 * dx + 0.5 * dy,
    ]
    stencil = [eval_states_fn(k_frac + sh) for sh in shifts]
    return fd_observables_from_stencil(stencil, band_indices, occ_indices, vbm, cbm, dk=dk, deg_tol=deg_tol)


def eval_wann_rfull(r_int, h_r, r_w, r2_w, k_frac, lat, band_indices, occ_indices,
                    vbm, cbm, deg_tol=DEG_TOL, s_r=None):
    """Exact WYS 2006 / Wannier90 analytical evaluation for orthogonal Wannier model.

    If s_r is provided (non-orthogonal model like C1n), computes exact Löwdin-orthogonalized
    H_orth(k) = S(k)^{-1/2} H(k) S(k)^{-1/2} and its exact analytical k-derivatives via the
    Daleckii-Krein / Loewner Fréchet derivative of S(k)^{-1/2}.
    """
    k_frac = np.atleast_2d(k_frac)
    nk = len(k_frac)
    R_cart = r_int @ lat.T
    phase = np.exp(2j * np.pi * k_frac @ r_int.T)

    H = fourier(phase, h_r)
    H = 0.5 * (H + H.conj().swapaxes(-1, -2))
    dHx = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 0], h_r)
    dHy = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 1], h_r)
    dHx = 0.5 * (dHx + dHx.conj().swapaxes(-1, -2))
    dHy = 0.5 * (dHy + dHy.conj().swapaxes(-1, -2))

    if s_r is not None:
        S = fourier(phase, s_r)
        S = 0.5 * (S + S.conj().swapaxes(-1, -2))
        dSx = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 0], s_r)
        dSy = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 1], s_r)
        dSx = 0.5 * (dSx + dSx.conj().swapaxes(-1, -2))
        dSy = 0.5 * (dSy + dSy.conj().swapaxes(-1, -2))
        w, u = np.linalg.eigh(S)
        if np.min(w) <= 0:
            raise ValueError(f"Non-positive overlap eigenvalue in eval_wann_rfull: {np.min(w)}")
        sq = np.sqrt(w)
        uh = u.conj().swapaxes(-1, -2)
        sinv = (u * (1.0 / sq)[:, None, :]) @ uh
        # Exact Loewner matrix for f(lam) = lam^{-1/2}:
        # (lam_a^{-1/2} - lam_b^{-1/2}) / (lam_a - lam_b) = -1 / (sqrt(lam_a*lam_b)*(sqrt(lam_a)+sqrt(lam_b)))
        K = -1.0 / (sq[:, :, None] * sq[:, None, :] * (sq[:, :, None] + sq[:, None, :]))
        dSinv_x = u @ (K * (uh @ dSx @ u)) @ uh
        dSinv_y = u @ (K * (uh @ dSy @ u)) @ uh
        H_o = sinv @ H @ sinv
        dHx_o = dSinv_x @ H @ sinv + sinv @ dHx @ sinv + sinv @ H @ dSinv_x
        dHy_o = dSinv_y @ H @ sinv + sinv @ dHy @ sinv + sinv @ H @ dSinv_y
        H = 0.5 * (H_o + H_o.conj().swapaxes(-1, -2))
        dHx = 0.5 * (dHx_o + dHx_o.conj().swapaxes(-1, -2))
        dHy = 0.5 * (dHy_o + dHy_o.conj().swapaxes(-1, -2))

    Ax = fourier(phase, r_w[:, 0]); Ax = 0.5 * (Ax + Ax.conj().swapaxes(-1, -2))
    Ay = fourier(phase, r_w[:, 1]); Ay = 0.5 * (Ay + Ay.conj().swapaxes(-1, -2))
    dAx_y = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 1], r_w[:, 0])
    dAy_x = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 0], r_w[:, 1])
    dAx_x = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 0], r_w[:, 0])
    dAy_y = np.einsum("kr,r,rij->kij", phase, 1j * R_cart[:, 1], r_w[:, 1])

    Omega_bar = dAy_x - dAx_y - 1j * (Ax @ Ay - Ay @ Ax)
    Omega_bar = 0.5 * (Omega_bar + Omega_bar.conj().swapaxes(-1, -2))

    if r2_w is not None:
        B_tr = fourier(phase, r2_w)
        B_tr = 0.5 * (B_tr + B_tr.conj().swapaxes(-1, -2))
        G_out = B_tr + 1j * (dAx_x + dAy_y) - (Ax @ Ax + Ay @ Ay)
        G_out = 0.5 * (G_out + G_out.conj().swapaxes(-1, -2))
    else:
        G_out = None

    E0, V = np.linalg.eigh(H)
    nb = len(band_indices)
    tr_g_in = np.zeros((nk, nb))
    tr_g_tot = np.zeros((nk, nb))
    omega = np.zeros((nk, nb))
    tr_g_occ_in = np.zeros(nk)
    tr_g_occ_tot = np.zeros(nk)
    omega_occ = np.zeros(nk)
    v2_cv = np.zeros(nk)

    occ_arr = np.asarray(occ_indices, dtype=int)
    nw = H.shape[-1]

    for ik in range(nk):
        Vk = V[ik]
        ek = E0[ik]
        Vx = Vk.conj().T @ dHx[ik] @ Vk
        Vy = Vk.conj().T @ dHy[ik] @ Vk
        Ax_b = Vk.conj().T @ Ax[ik] @ Vk
        Ay_b = Vk.conj().T @ Ay[ik] @ Vk
        dE = ek[:, None] - ek[None, :]
        vx_full = Vx + 1j * dE * Ax_b
        vy_full = Vy + 1j * dE * Ay_b

        grp_v = np.where(np.abs(ek - ek[vbm]) < deg_tol)[0]
        grp_c = np.where(np.abs(ek - ek[cbm]) < deg_tol)[0]
        v2_cv[ik] = np.sum(
            np.abs(vx_full[np.ix_(grp_c, grp_v)]) ** 2
            + np.abs(vy_full[np.ix_(grp_c, grp_v)]) ** 2
        )

        Om_b = Vk.conj().T @ Omega_bar[ik] @ Vk
        Gout_b = (Vk.conj().T @ G_out[ik] @ Vk) if G_out is not None else None

        # Occupied manifold (internal transitions occ <-> occ cancel!)
        unocc_mask = np.ones(nw, dtype=bool)
        unocc_mask[occ_arr] = False
        g_o_in = 0.0
        om_o = 0.0
        for n_i in occ_arr:
            denom = ek[n_i] - ek[unocc_mask]
            Amn_x = 1j * vx_full[unocc_mask, n_i] / denom
            Amn_y = 1j * vy_full[unocc_mask, n_i] / denom
            g_o_in += np.sum(np.abs(Amn_x) ** 2 + np.abs(Amn_y) ** 2)
            om_o += -2.0 * np.imag(np.sum(Amn_x.conj() * Amn_y)) + np.real(Om_b[n_i, n_i])
        tr_g_occ_in[ik] = g_o_in
        omega_occ[ik] = om_o
        if Gout_b is not None:
            tr_g_occ_tot[ik] = g_o_in + np.real(np.sum(np.diag(Gout_b)[occ_arr]))
        else:
            tr_g_occ_tot[ik] = g_o_in

        for ib, b in enumerate(band_indices):
            grp = np.where(np.abs(ek - ek[b]) < deg_tol)[0]
            deg = len(grp)
            mask = np.ones(nw, dtype=bool)
            mask[grp] = False
            g_in_sum = 0.0
            om_sum = 0.0
            for n_i in grp:
                denom = ek[n_i] - ek[mask]
                Amn_x = 1j * vx_full[mask, n_i] / denom
                Amn_y = 1j * vy_full[mask, n_i] / denom
                g_in_sum += np.sum(np.abs(Amn_x) ** 2 + np.abs(Amn_y) ** 2)
                om_sum += -2.0 * np.imag(np.sum(Amn_x.conj() * Amn_y)) + np.real(Om_b[n_i, n_i])
            tr_g_in[ik, ib] = g_in_sum / deg
            omega[ik, ib] = om_sum / deg
            if Gout_b is not None:
                tr_g_tot[ik, ib] = (g_in_sum + np.real(np.sum(np.diag(Gout_b)[grp]))) / deg
            else:
                tr_g_tot[ik, ib] = tr_g_in[ik, ib]

    return E0, tr_g_in, tr_g_tot, omega, tr_g_occ_in, tr_g_occ_tot, omega_occ, v2_cv


def error_stats(pred, ref):
    pred = np.asarray(pred, dtype=float).ravel()
    ref = np.asarray(ref, dtype=float).ravel()
    diff = pred - ref
    ref_rms = float(np.sqrt(np.mean(ref ** 2)))
    rel_rms = float(100.0 * np.sqrt(np.mean(diff ** 2)) / ref_rms) if ref_rms > 0 else float("nan")
    ref_mae = float(np.mean(np.abs(ref)))
    rel_mae = float(100.0 * np.mean(np.abs(diff)) / ref_mae) if ref_mae > 0 else float("nan")
    denom = np.maximum(np.abs(ref), 0.1 * ref_rms)
    med_rel = float(100.0 * np.median(np.abs(diff) / denom)) if ref_rms > 0 else float("nan")
    if np.std(pred) > 0 and np.std(ref) > 0:
        corr = float(np.corrcoef(pred, ref)[0, 1])
    else:
        corr = float("nan")
    return dict(rel_rms_pct=rel_rms, rel_mae_pct=rel_mae, med_rel_pct=med_rel,
                corr=corr, ref_rms=ref_rms, n_pts=int(ref.size))


def run_material(material, shells=(1, 2)):
    t0 = time.monotonic()
    root = Path(os.environ["AW_DATA"])
    old = root / "restart-e3"
    e4 = root / "restart-e4"
    src = root / "l7-dual-36mat-20261201/runs" / material
    meta = json.loads((src / "run.json").read_text())
    ao = AO(meta["inputs"])
    tau_ao = get_tau_ao(ao)
    n, offset, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model = Model(base, mesh=mesh)
    val = val_kpoints()

    # Exact AO reference bands on val_kpoints to identify Ef window, VBM, CBM, near-degeneracies
    H_ao_v, S_ao_v = matrices(ao, val)
    evals_ao_full = np.array([eigvalsh(h, s) for h, s in zip(H_ao_v, S_ao_v)])
    target_val = evals_ao_full[:, offset:offset + n]

    # Identify VBM (highest band whose max <= Ef + 0.05) and CBM (next band)
    # Works for all 7 semiconductors AND graphene (b=3 max=-0.08, b=4 min=+0.095 on val)
    below_ef = np.where(target_val.max(axis=0) <= ao.ef + 0.05)[0]
    vbm = int(below_ef[-1])
    cbm = vbm + 1
    assert cbm < n, f"{material}: no conduction band in target (vbm={vbm}, n={n})"
    occ_rel = list(range(0, vbm + 1))

    # Window mask: Ef+-2.0 eV; fallback Ef+-3.5 eV for wide-gap hBN (empty at +-2.0 eV)
    win_ev = 2.0
    in_win = np.abs(target_val - ao.ef) <= win_ev
    if not in_win.any():
        win_ev = 3.5
        in_win = np.abs(target_val - ao.ef) <= win_ev
    win_label = f"Ef+-{win_ev:g}eV"
    band_rel = np.where(in_win.any(axis=0))[0].tolist()

    # Compute exact neighbor gap in full AO spectrum for each band in band_rel + vbm/cbm
    nao_tot = evals_ao_full.shape[1]
    def gap_in_ao(b_rel):
        ab = offset + b_rel
        g_lo = np.abs(evals_ao_full[:, ab] - evals_ao_full[:, ab - 1]) if ab > 0 else np.full(len(val), 1e9)
        g_hi = np.abs(evals_ao_full[:, ab + 1] - evals_ao_full[:, ab]) if ab + 1 < nao_tot else np.full(len(val), 1e9)
        return np.minimum(g_lo, g_hi)

    band_mask = np.zeros((len(val), len(band_rel)), dtype=bool)
    n_excl_band = 0
    for ib, b in enumerate(band_rel):
        in_b = in_win[:, b]
        ok_b = gap_in_ao(b) >= GAP_EXCL_EV
        band_mask[:, ib] = in_b & ok_b
        n_excl_band += int((in_b & ~ok_b).sum())

    v2_mask = (gap_in_ao(vbm) >= GAP_EXCL_EV) & (gap_in_ao(cbm) >= GAP_EXCL_EV)
    n_excl_v2 = int((~v2_mask).sum())

    # 1. Precompute AO 9-stencil cache once per material & evaluate AO reference
    ao_cache = make_ao_stencil_cache(ao, val, ao.B, dk=FD_DK)
    ao_bands = [offset + b for b in band_rel]
    ao_occ = [offset + b for b in occ_rel]
    ao_stencil = [eval_ao_from_cache(entry, tau_ao, ao.B) for entry in ao_cache]
    E_ao, g_ao, om_ao, g_occ_ao, om_occ_ao, v2_ao = fd_observables_from_stencil(
        ao_stencil, ao_bands, ao_occ, offset + vbm, offset + cbm
    )
    assert np.allclose(E_ao[:, offset:offset + n], target_val, atol=1e-7)
    if material not in NON_CENTRO:
        assert np.sqrt(np.mean(om_ao[band_mask] ** 2)) < 1e-4, f"{material}: nonzero centrosymmetric Omega!"

    # 2. Build B0 Wannier position operators once per material
    tau_w, r_w_full, r2_w_full = build_b0_position_operators(ao, tau_ao, base, mesh)

    # Sanity check: untruncated B0-rfull vs AO-ref (stored in diagnostics)
    r_w_sym = symmetrize_r_op(model.r, r_w_full)
    r2_w_sym = symmetrize_r_op(model.r, r2_w_full)
    _, g_u_in, g_u_tot, om_u, _, g_u_occ_tot, om_u_occ, v2_u = eval_wann_rfull(
        model.r, model.h, r_w_sym, r2_w_sym, val, ao.lat, band_rel, occ_rel, vbm, cbm
    )
    untrunc_diag = dict(
        material=material,
        tr_g_in_pct=error_stats(g_u_in[band_mask], g_ao[band_mask])["rel_rms_pct"],
        tr_g_r2_pct=error_stats(g_u_tot[band_mask], g_ao[band_mask])["rel_rms_pct"],
        tr_g_occ_r2_pct=error_stats(g_u_occ_tot, g_occ_ao)["rel_rms_pct"],
        v2_cv_pct=error_stats(v2_u[v2_mask], v2_ao[v2_mask])["rel_rms_pct"],
        omega_pct=(error_stats(om_u[band_mask], om_ao[band_mask])["rel_rms_pct"]
                   if material in NON_CENTRO else None),
        omega_occ_pct=(error_stats(om_u_occ, om_occ_ao)["rel_rms_pct"]
                       if material in NON_CENTRO else None),
    )

    rows = []
    e3_rows = list(csv.DictReader((old / "dev8_summary.csv").open()))
    for shell in shells:
        row_e3 = next(v for v in e3_rows if v["material"] == material and int(v["shell"]) == shell)
        folder_d1 = next((old / "fits").glob(
            f"{material}-r2-{nw - n}-{shell}-4-{row_e3['picked_seed']}-mu{float(row_e3['picked_mu']):g}-sc1-K1000-active"
        ))
        d1_meta = json.loads((folder_d1 / "result.json").read_text())
        radius_A = float(d1_meta["radius_A"])
        keep = np.linalg.norm(model.r @ ao.lat.T, axis=1) <= radius_A + 1e-8
        r_cut = model.r[keep]
        h_b0 = model.h[keep]
        rw_cut = symmetrize_r_op(r_cut, r_w_full[keep])
        r2w_cut = symmetrize_r_op(r_cut, r2_w_full[keep])

        # Load E4a C1o and C1n selected models + cross-check band RMS against comparison.json
        comp_o = json.loads((e4 / "fits" / material / str(shell) / "C1o" / "comparison.json").read_text())
        comp_n = json.loads((e4 / "fits" / material / str(shell) / "C1n" / "comparison.json").read_text())
        with np.load(e4 / "fits" / material / str(shell) / "C1o" / f"{comp_o['selected']['seed']}.npz") as z:
            r_c1o, h_c1o = z["r"], z["h"]
        with np.load(e4 / "fits" / material / str(shell) / "C1n" / f"{comp_n['selected']['seed']}.npz") as z:
            r_c1n, h_c1n, s_c1n = z["r"], z["h"], z["s"]
        assert np.array_equal(r_c1o, r_cut) and np.array_equal(r_c1n, r_cut)

        # Load D1 model
        with np.load(folder_d1 / "model.npz") as z:
            d1_r, d1_c = z["r"], z["c"]
        tau_d1 = compute_d1_centers(ao, tau_ao, d1_r, d1_c, mesh)

        # Evaluate all model arms
        arm_results = {}

        # (1) B0-diag
        E_bd, g_bd, om_bd, g_occ_bd, om_occ_bd, v2_bd = fd_observables(
            lambda k: eval_tb_orth_eig(r_cut, h_b0, None, tau_w, k, ao.B),
            val, ao.B, band_rel, occ_rel, vbm, cbm
        )
        rms_b0 = rms(E_bd[:, :n] - target_val, target_val, ao.ef)
        assert np.allclose(np.array(rms_b0, float), np.array(comp_o["B0"]["rms"], float),
                           atol=1e-5, equal_nan=True), f"{material} s{shell} B0 band RMS mismatch!"
        arm_results["B0-diag"] = (rms_b0, g_bd, om_bd, g_occ_bd, om_occ_bd, v2_bd)

        # (2) B0-rfull and (3) B0-rfull+r2
        E_bf, g_bf_in, g_bf_tot, om_bf, g_occ_bf_in, g_occ_bf_tot, om_occ_bf, v2_bf = eval_wann_rfull(
            r_cut, h_b0, rw_cut, r2w_cut, val, ao.lat, band_rel, occ_rel, vbm, cbm
        )
        assert np.allclose(E_bf[:, :n], E_bd[:, :n], atol=1e-7)
        arm_results["B0-rfull"] = (rms_b0, g_bf_in, om_bf, g_occ_bf_in, om_occ_bf, v2_bf)
        arm_results["B0-rfull+r2"] = (rms_b0, g_bf_tot, om_bf, g_occ_bf_tot, om_occ_bf, v2_bf)

        # (4) D1-diag
        d1d_stencil = [eval_d1_diag_from_cache(entry, d1_r, d1_c, tau_d1, ao.B) for entry in ao_cache]
        E_d1d, g_d1d, om_d1d, g_occ_d1d, om_occ_d1d, v2_d1d = fd_observables_from_stencil(
            d1d_stencil, band_rel, occ_rel, vbm, cbm
        )
        rms_d1 = rms(E_d1d[:, :n] - target_val, target_val, ao.ef)
        assert np.allclose(np.array(rms_d1, float), np.array(comp_o["D1"]["rms"], float),
                           atol=1e-4, equal_nan=True), f"{material} s{shell} D1 band RMS mismatch!"
        arm_results["D1-diag"] = (rms_d1, g_d1d, om_d1d, g_occ_d1d, om_occ_d1d, v2_d1d)

        # (5) D1-full (explicit AO wavefunctions)
        d1f_stencil = [eval_d1_full_from_cache(entry, tau_ao, d1_r, d1_c, ao.B) for entry in ao_cache]
        E_d1f, g_d1f, om_d1f, g_occ_d1f, om_occ_d1f, v2_d1f = fd_observables_from_stencil(
            d1f_stencil, band_rel, occ_rel, vbm, cbm
        )
        assert np.allclose(E_d1f[:, :n], E_d1d[:, :n], atol=1e-6)
        arm_results["D1-full"] = (rms_d1, g_d1f, om_d1f, g_occ_d1f, om_occ_d1f, v2_d1f)

        # (6) C1o
        E_co, g_co, om_co, g_occ_co, om_occ_co, v2_co = fd_observables(
            lambda k: eval_tb_orth_eig(r_c1o, h_c1o, None, tau_w, k, ao.B),
            val, ao.B, band_rel, occ_rel, vbm, cbm
        )
        rms_co = rms(E_co[:, :n] - target_val, target_val, ao.ef)
        assert np.allclose(np.array(rms_co, float), np.array(comp_o["selected"]["validation"]["rms"], float),
                           atol=1e-5, equal_nan=True), f"{material} s{shell} C1o band RMS mismatch!"
        arm_results["C1o"] = (rms_co, g_co, om_co, g_occ_co, om_occ_co, v2_co)

        # (7) C1n
        E_cn, g_cn, om_cn, g_occ_cn, om_occ_cn, v2_cn = fd_observables(
            lambda k: eval_tb_orth_eig(r_c1n, h_c1n, s_c1n, tau_w, k, ao.B),
            val, ao.B, band_rel, occ_rel, vbm, cbm
        )
        rms_cn = rms(E_cn[:, :n] - target_val, target_val, ao.ef)
        assert np.allclose(np.array(rms_cn, float), np.array(comp_n["selected"]["validation"]["rms"], float),
                           atol=1e-5, equal_nan=True), f"{material} s{shell} C1n band RMS mismatch!"
        arm_results["C1n"] = (rms_cn, g_cn, om_cn, g_occ_cn, om_occ_cn, v2_cn)

        # (8) C1o+r and (9) C1o+r+r2: C1o H(R) + borrowed B0 truncated r_W(R) / r2_W(R)
        E_cor, g_cor_in, g_cor_tot, om_cor, g_occ_cor_in, g_occ_cor_tot, om_occ_cor, v2_cor = eval_wann_rfull(
            r_c1o, h_c1o, rw_cut, r2w_cut, val, ao.lat, band_rel, occ_rel, vbm, cbm
        )
        assert np.allclose(E_cor[:, :n], E_co[:, :n], atol=1e-7)
        arm_results["C1o+r"] = (rms_co, g_cor_in, om_cor, g_occ_cor_in, om_occ_cor, v2_cor)
        arm_results["C1o+r+r2"] = (rms_co, g_cor_tot, om_cor, g_occ_cor_tot, om_occ_cor, v2_cor)

        # (10) C1n+r and (11) C1n+r+r2: C1n Löwdin-orthogonalized H_orth(k) + borrowed B0 truncated r_W(R) / r2_W(R)
        E_cnr, g_cnr_in, g_cnr_tot, om_cnr, g_occ_cnr_in, g_occ_cnr_tot, om_occ_cnr, v2_cnr = eval_wann_rfull(
            r_c1n, h_c1n, rw_cut, r2w_cut, val, ao.lat, band_rel, occ_rel, vbm, cbm, s_r=s_c1n
        )
        assert np.allclose(E_cnr[:, :n], E_cn[:, :n], atol=1e-7)
        arm_results["C1n+r"] = (rms_cn, g_cnr_in, om_cnr, g_occ_cnr_in, om_occ_cnr, v2_cnr)
        arm_results["C1n+r+r2"] = (rms_cn, g_cnr_tot, om_cnr, g_occ_cnr_tot, om_occ_cnr, v2_cnr)

        # Emit tidy rows
        for arm_name, (b_rms, g_m, om_m, g_o_m, om_o_m, v2_m) in arm_results.items():
            quants = [
                ("tr_g", g_m[band_mask], g_ao[band_mask], win_label, n_excl_band),
                ("tr_g_occ", g_o_m, g_occ_ao, "occ_all512", 0),
                ("v2_cv", v2_m[v2_mask], v2_ao[v2_mask], "vbm_cbm", n_excl_v2),
            ]
            if material in NON_CENTRO:
                quants.insert(1, ("omega", om_m[band_mask], om_ao[band_mask], win_label, n_excl_band))
                quants.insert(3, ("omega_occ", om_o_m, om_occ_ao, "occ_all512", 0))
            for q_name, pred, ref, w_tag, n_ex in quants:
                if arm_name.endswith("+r2") and q_name not in ("tr_g", "tr_g_occ"):
                    continue
                st = error_stats(pred, ref)
                rows.append(dict(
                    material=material,
                    shell=shell,
                    radius_A=round(radius_A, 4),
                    model=arm_name,
                    quantity=q_name,
                    window=w_tag,
                    rel_rms_pct=round(st["rel_rms_pct"], 4),
                    rel_mae_pct=round(st["rel_mae_pct"], 4),
                    med_rel_pct=round(st["med_rel_pct"], 4),
                    corr=round(st["corr"], 6),
                    band_all_meV=round(b_rms[0], 4),
                    band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                    ref_rms=round(st["ref_rms"], 6),
                    n_pts=st["n_pts"],
                    n_excl=n_ex,
                ))

    elapsed = time.monotonic() - t0
    print(f"[{material:8s}] done in {elapsed:5.1f}s | untrunc B0-rfull: "
          f"tr_g(+r2)={untrunc_diag['tr_g_r2_pct']:.3f}%, "
          f"tr_g(in)={untrunc_diag['tr_g_in_pct']:.2f}%, "
          f"v2={untrunc_diag['v2_cv_pct']:.3f}%"
          + (f", Om={untrunc_diag['omega_pct']:.3f}%" if untrunc_diag['omega_pct'] is not None else ""),
          flush=True)
    return rows, untrunc_diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--materials", nargs="+", default=DEV8)
    p.add_argument("--shells", nargs="+", type=int, default=[1, 2])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="s2_table.csv")
    p.add_argument("--diag-out", default="s2_untrunc_diag.json")
    args = p.parse_args()

    t0 = time.monotonic()
    all_rows = []
    all_diags = []
    if args.workers > 1 and len(args.materials) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_material, m, tuple(args.shells)) for m in args.materials]
            for f in futs:
                r, d = f.result()
                all_rows.extend(r)
                all_diags.append(d)
    else:
        for m in args.materials:
            r, d = run_material(m, tuple(args.shells))
            all_rows.extend(r)
            all_diags.append(d)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    Path(args.diag_out).write_text(json.dumps(all_diags, indent=2) + "\n")
    print(f"Wrote {len(all_rows)} rows to {out_path} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
