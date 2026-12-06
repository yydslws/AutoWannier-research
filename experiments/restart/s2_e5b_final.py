"""Merged E5b Final Evaluation (Section 8 of restart-s2-summary.md).

Evaluates B0-rfull, C1o+r, C1n+r, C1-reg, J1, J2 alongside restart-e5b's P0-P4
under:
  - Exact OpenMX OLPpo position operators for the 6 exact-moment materials
    (BP, GaN, InSe, WS2, graphene, hBN); MoS2 and GaS remain atom-centered
    (tagged olppo=False and excluded from the 6-material main tables).
  - Exact expanded WYS Berry curvature formula (Kubo uses dH only; curl = dx Ay - dy Ax,
    no -i[Ax, Ay]), verified on hBN via gauge-invariant projector finite differences
    for both exact AO truth and fitted J2.
  - Shared independent 512-point k-grid restart-s2/final_kpts.npy
    (rng(20261206), disjoint from dev/val/check), evaluated strictly ONCE per model.

Dev-only fixes included:
  1. Objective scaled to meV^2 (band_scale = 1e6) so L-BFGS-B gtol=1e-7 never
     terminates at nit=0 on small eV^2 losses.
  2. GROUP_TOL_EV = 0.05 eV + strict gap backtracking guard in L_proj to prevent
     target/buffer band-crossing cusps (which caused nit=0..4 early stops on
     hBN/GaS/InSe).
  3. Frontier weighting automatically uses Ef+-3.5 eV when Ef+-2.0 eV is empty
     (hBN), and J2 directly optimizes exact AO optical strength + exact AO WYS
     Omega_occ jointly with L_band + lam * L_proj + gentle A_b0r ridge anchor.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import minimize

from e4_direct import Hoppings
from r2_core import AO, Model, adj, capacity, dev_kpoints, matrices, rms
from e5b_core import (
    FixedHFitter,
    JointP4Fitter,
    MaskedHermitianBasis,
    ao_lowdin_quantities,
    build_transition_spec,
    extract_b0_and_masks,
    fourier,
    fourier_deriv,
    native_ao_conn_blocks,
    occupied_curvature_subset,
    occupied_metric_trace_subset,
    power_and_deriv,
)
from s2_probe import (
    GAP_EXCL_EV,
    build_b0_position_operators,
    error_stats,
    get_tau_ao,
    symmetrize_r_op,
)

OLPPO_MATS = ["WS2", "BP", "GaN", "hBN", "graphene", "InSe"]
ATOM_MATS = ["MoS2", "GaS"]
ALL_MATS = OLPPO_MATS + ATOM_MATS
NON_CENTRO = {"BP", "GaN", "GaS", "InSe", "MoS2", "WS2", "hBN"}

MU_SWEEP = (1e-4, 1e-3, 1e-2)
LAM_SWEEP = (1e-3, 1e-2, 1e-1)
GROUP_TOL_EV = 0.05
DEG_TOL = 1e-3
BAND_SCALE = 1e6
J2_ALPHA_GEOM = 0.2
J2_RIDGE_A = 1e-4


def group_bands(ek, n, tol=GROUP_TOL_EV):
    """Group all nw bands by gap < tol; keep degenerate groups strictly inside 0..n-1."""
    nw = len(ek)
    groups, cur = [], [0]
    for i in range(1, nw):
        if ek[i] - ek[i - 1] < tol:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return [g for g in groups if g[-1] < n]


def get_win_ev(e_target, ef):
    """Use Ef+-2.0 eV by default; automatically widen to Ef+-3.5 eV if empty (e.g. hBN)."""
    if (np.abs(e_target - ef) <= 2.0).any():
        return 2.0
    return 3.5


def atom_centered_ao_lowdin_quantities(ao, tau_ao, k):
    """Atom-centered TB-Löwdin AO quantities (for MoS2/GaS lacking openmx.scfout)."""
    h = fourier(ao.r, ao.h, k)
    s = fourier(ao.r, ao.s, k)
    dh = fourier_deriv(ao.r, ao.lat, ao.h, k)
    ds = fourier_deriv(ao.r, ao.lat, ao.s, k)
    _, s_invhalf, d_invhalf = power_and_deriv(s, ds)
    ht = s_invhalf @ h @ s_invhalf
    ht = 0.5 * (ht + adj(ht))
    dht = []
    for axis in range(2):
        dh_a = (
            d_invhalf[axis] @ h @ s_invhalf
            + s_invhalf @ dh[axis] @ s_invhalf
            + s_invhalf @ h @ d_invhalf[axis]
        )
        dht.append(0.5 * (dh_a + adj(dh_a)))
    nao = ht.shape[-1]
    a_low = []
    for axis in range(2):
        mat = np.zeros((len(k), nao, nao), dtype=complex)
        mat[:, np.arange(nao), np.arange(nao)] = tau_ao[:, axis]
        a_low.append(mat)
    return ht, dht, a_low


def eval_ao_truth_full(ao, conn, tau_ao, k, off, n, nocc, band_rel, win_ev,
                       is_graphene=False, compute_omega=True, batch_size=32):
    """Exact AO truth (OLPpo if conn is not None, else atom-centered) under exact WYS formula."""
    nk = len(k)
    nb = len(band_rel)
    eps = 1e-5
    shifts = np.linalg.solve(
        ao.B, (eps * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])).T
    ).T
    idx_occ = np.arange(off, off + nocc)
    iv = nocc - 1

    e_full = np.zeros((nk, ao.h.shape[1]), dtype=float)
    e_target = np.zeros((nk, n), dtype=float)
    vcv_sq = np.zeros(nk, dtype=float)
    omega_occ = np.zeros(nk, dtype=float)
    trg_occ = np.zeros(nk, dtype=float)
    omega_band = np.zeros((nk, nb), dtype=float)
    trg_band = np.zeros((nk, nb), dtype=float)
    v_target_sq = np.zeros((nk, 2, n, n), dtype=float)

    for start in range(0, nk, batch_size):
        sl = slice(start, min(nk, start + batch_size))
        kb = k[sl]
        nb_pts = len(kb)
        if compute_omega and conn is not None:
            k5 = (kb[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
            ht5, dht5, al5 = ao_lowdin_quantities(ao, conn, k5)
            ht = ht5.reshape(nb_pts, 5, *ht5.shape[1:])[:, 0]
            dht = [d.reshape(nb_pts, 5, *d.shape[1:])[:, 0] for d in dht5]
            a_all = [a.reshape(nb_pts, 5, *a.shape[1:]) for a in al5]
            a_c = [a[:, 0] for a in a_all]
            curl = (
                (a_all[1][:, 1] - a_all[1][:, 2]) / (2.0 * eps)
                - (a_all[0][:, 3] - a_all[0][:, 4]) / (2.0 * eps)
            )
            curl = 0.5 * (curl + adj(curl))
        elif conn is not None:
            ht, dht, a_c = ao_lowdin_quantities(ao, conn, kb)
            curl = None
        else:
            ht, dht, a_c = atom_centered_ao_lowdin_quantities(ao, tau_ao, kb)
            curl = np.zeros_like(ht)

        e, u = np.linalg.eigh(ht)
        e_full[sl] = e
        e_target[sl] = e[:, off:off + n]
        u_t = u[:, :, off:off + n]
        u_t_adj = adj(u_t)

        for axis in range(2):
            v_op = dht[axis] + 1j * (ht @ a_c[axis] - a_c[axis] @ ht)
            v_eig = u_t_adj @ v_op @ u_t
            v_target_sq[sl, axis] = np.abs(v_eig) ** 2

        # Degenerate-shell VBM-CBM |v_cv|^2
        for loc_i in range(nb_pts):
            ek = e_target[start + loc_i]
            gv = np.where(np.abs(ek - ek[iv]) < DEG_TOL)[0]
            gc = np.where(np.abs(ek - ek[iv + 1]) < DEG_TOL)[0]
            vcv_sq[start + loc_i] = float(
                np.sum(v_target_sq[start + loc_i, 0][np.ix_(gv, gc)])
                + np.sum(v_target_sq[start + loc_i, 1][np.ix_(gv, gc)])
            )

        if compute_omega:
            gaps = e[:, off + nocc] - e[:, off + nocc - 1]
            safe = gaps > 1e-4
            if np.any(safe):
                omega_occ[sl][safe] = occupied_curvature_subset(
                    e[safe], u[safe], [d[safe] for d in dht], [a[safe] for a in a_c], curl[safe], idx_occ
                )
                trg_occ[sl][safe] = occupied_metric_trace_subset(
                    e[safe], u[safe], [d[safe] for d in dht], [a[safe] for a in a_c], idx_occ
                )
            # Precompute eigenbasis matrices ONCE per batch for fast single-band WYS evaluation
            u_adj_all = adj(u)
            dhx_e = u_adj_all @ dht[0] @ u
            dhy_e = u_adj_all @ dht[1] @ u
            ax_e = u_adj_all @ a_c[0] @ u
            ay_e = u_adj_all @ a_c[1] @ u
            curl_diag = np.sum(u.conj() * (curl @ u), axis=1).real
            nao_m = e.shape[-1]
            for loc_i in range(nb_pts):
                ek_all = e[loc_i]
                for ib, b in enumerate(band_rel):
                    ab = off + b
                    grp = np.where(np.abs(ek_all - ek_all[ab]) < DEG_TOL)[0]
                    mask_out = np.ones(nao_m, dtype=bool)
                    mask_out[grp] = False
                    g_mat = ek_all[grp, None] - ek_all[None, mask_out]
                    if np.min(np.abs(g_mat)) < 1e-5:
                        continue
                    idx_ge = np.ix_(grp, mask_out)
                    dx = dhx_e[loc_i][idx_ge] / g_mat
                    dy = dhy_e[loc_i][idx_ge] / g_mat
                    ax_g = ax_e[loc_i][idx_ge]
                    ay_g = ay_e[loc_i][idx_ge]
                    om_g = (
                        float(curl_diag[loc_i, grp].sum())
                        + float(np.sum(2.0 * (dx * ay_g.conj() - dy * ax_g.conj()).real - 2.0 * (dx * dy.conj()).imag))
                    )
                    trg_g = float(np.sum(np.abs(dx + 1j * ax_g) ** 2 + np.abs(dy + 1j * ay_g) ** 2))
                    omega_band[start + loc_i, ib] = om_g / len(grp)
                    trg_band[start + loc_i, ib] = trg_g / len(grp)

    specs = build_transition_spec(e_target, ao.ef, nocc, win_ev)
    opt_ref_flat = []
    for k_i, pairs in enumerate(specs):
        for gv, gc in pairs:
            for axis in range(2):
                opt_ref_flat.append(float(v_target_sq[k_i, axis][np.ix_(gv, gc)].sum()))
    opt_ref_flat = np.array(opt_ref_flat, dtype=float)

    # Masks matching s2_probe.py
    nao_tot = e_full.shape[1]
    in_win = np.abs(e_target - ao.ef) <= win_ev

    def gap_in_ao(b_rel):
        ab = off + b_rel
        g_lo = np.abs(e_full[:, ab] - e_full[:, ab - 1]) if ab > 0 else np.full(nk, 1e9)
        g_hi = np.abs(e_full[:, ab + 1] - e_full[:, ab]) if ab + 1 < nao_tot else np.full(nk, 1e9)
        return np.minimum(g_lo, g_hi)

    band_mask = np.zeros((nk, nb), dtype=bool)
    n_excl_band = 0
    for ib, b in enumerate(band_rel):
        in_b = in_win[:, b]
        ok_b = gap_in_ao(b) >= GAP_EXCL_EV
        band_mask[:, ib] = in_b & ok_b
        n_excl_band += int((in_b & ~ok_b).sum())
    v2_mask = (gap_in_ao(iv) >= GAP_EXCL_EV) & (gap_in_ao(iv + 1) >= GAP_EXCL_EV)
    n_excl_v2 = int((~v2_mask).sum())

    return dict(
        e_full=e_full,
        e_target=e_target,
        vcv_sq=vcv_sq,
        omega_occ=omega_occ,
        trg_occ=trg_occ,
        omega_band=omega_band,
        trg_band=trg_band,
        specs=specs,
        opt_ref_flat=opt_ref_flat,
        band_mask=band_mask,
        v2_mask=v2_mask,
        n_excl_band=n_excl_band,
        n_excl_v2=n_excl_v2,
    )


def eval_model_wys(r_int, lat, h_blocks, A_blocks, k, n, nocc, band_rel, specs, s_blocks=None):
    """Exact expanded WYS evaluation for orthogonal (or Löwdin non-orthogonal) Wannier model.

    A_blocks has shape (2, nR, nw, nw).
    """
    nk = len(k)
    nb = len(band_rel)
    hk = fourier(r_int, h_blocks, k)
    hk = 0.5 * (hk + adj(hk))
    dhk = [0.5 * (d + adj(d)) for d in fourier_deriv(r_int, lat, h_blocks, k)]

    if s_blocks is not None:
        sk = fourier(r_int, s_blocks, k)
        sk = 0.5 * (sk + adj(sk))
        dsk = [0.5 * (d + adj(d)) for d in fourier_deriv(r_int, lat, s_blocks, k)]
        _, sinv, dsinv = power_and_deriv(sk, dsk)
        hk_o = sinv @ hk @ sinv
        hk_o = 0.5 * (hk_o + adj(hk_o))
        dhk_o = []
        for axis in range(2):
            d_o = dsinv[axis] @ hk @ sinv + sinv @ dhk[axis] @ sinv + sinv @ hk @ dsinv[axis]
            dhk_o.append(0.5 * (d_o + adj(d_o)))
        hk, dhk = hk_o, dhk_o

    ak = [0.5 * (fourier(r_int, A_blocks[axis], k) + adj(fourier(r_int, A_blocks[axis], k))) for axis in range(2)]
    curl = fourier_deriv(r_int, lat, A_blocks[1], k)[0] - fourier_deriv(r_int, lat, A_blocks[0], k)[1]
    curl = 0.5 * (curl + adj(curl))

    e, u = np.linalg.eigh(hk)
    u_t = u[:, :, :n]
    u_t_adj = adj(u_t)

    v_sq = np.zeros((nk, 2, n, n), dtype=float)
    for axis in range(2):
        v_op = dhk[axis] + 1j * (hk @ ak[axis] - ak[axis] @ hk)
        v_eig = u_t_adj @ v_op @ u_t
        v_sq[:, axis] = np.abs(v_eig) ** 2

    iv = nocc - 1
    vcv_sq = np.zeros(nk, dtype=float)
    for ki in range(nk):
        ek = e[ki, :n]
        gv = np.where(np.abs(ek - ek[iv]) < DEG_TOL)[0]
        gc = np.where(np.abs(ek - ek[iv + 1]) < DEG_TOL)[0]
        vcv_sq[ki] = float(
            np.sum(v_sq[ki, 0][np.ix_(gv, gc)]) + np.sum(v_sq[ki, 1][np.ix_(gv, gc)])
        )

    opt_flat = []
    for k_i, pairs in enumerate(specs):
        for gv, gc in pairs:
            for axis in range(2):
                opt_flat.append(float(v_sq[k_i, axis][np.ix_(gv, gc)].sum()))
    opt_flat = np.array(opt_flat, dtype=float)

    omega_occ = np.zeros(nk, dtype=float)
    trg_occ = np.zeros(nk, dtype=float)
    idx_occ = np.arange(nocc)
    gaps = e[:, nocc] - e[:, nocc - 1]
    safe = gaps > 1e-4
    if np.any(safe):
        omega_occ[safe] = occupied_curvature_subset(
            e[safe], u[safe], [d[safe] for d in dhk], [a[safe] for a in ak], curl[safe], idx_occ
        )
        trg_occ[safe] = occupied_metric_trace_subset(
            e[safe], u[safe], [d[safe] for d in dhk], [a[safe] for a in ak], idx_occ
        )

    omega_band = np.zeros((nk, nb), dtype=float)
    trg_band = np.zeros((nk, nb), dtype=float)
    nw = hk.shape[-1]
    u_adj_all = adj(u)
    dhx_e = u_adj_all @ dhk[0] @ u
    dhy_e = u_adj_all @ dhk[1] @ u
    ax_e = u_adj_all @ ak[0] @ u
    ay_e = u_adj_all @ ak[1] @ u
    curl_diag = np.sum(u.conj() * (curl @ u), axis=1).real
    for ki in range(nk):
        ek = e[ki]
        for ib, b in enumerate(band_rel):
            grp = np.where(np.abs(ek - ek[b]) < DEG_TOL)[0]
            mask_out = np.ones(nw, dtype=bool)
            mask_out[grp] = False
            g_mat = ek[grp, None] - ek[None, mask_out]
            if np.min(np.abs(g_mat)) < 1e-5:
                continue
            idx_ge = np.ix_(grp, mask_out)
            dx = dhx_e[ki][idx_ge] / g_mat
            dy = dhy_e[ki][idx_ge] / g_mat
            ax_g = ax_e[ki][idx_ge]
            ay_g = ay_e[ki][idx_ge]
            om_g = (
                float(curl_diag[ki, grp].sum())
                + float(np.sum(2.0 * (dx * ay_g.conj() - dy * ax_g.conj()).real - 2.0 * (dx * dy.conj()).imag))
            )
            trg_g = float(np.sum(np.abs(dx + 1j * ax_g) ** 2 + np.abs(dy + 1j * ay_g) ** 2))
            omega_band[ki, ib] = om_g / len(grp)
            trg_band[ki, ib] = trg_g / len(grp)

    return dict(
        e=e,
        vcv_sq=vcv_sq,
        opt_flat=opt_flat,
        omega_occ=omega_occ,
        trg_occ=trg_occ,
        omega_band=omega_band,
        trg_band=trg_band,
    )


def build_dev_projector_ref(model_b0, dev, n, nw, ef, win_ev):
    """Build untruncated B0 Wannier-basis band-group projector reference on dev_kpoints()."""
    Hf = fourier(model_b0.r, model_b0.h, dev)
    Hf = 0.5 * (Hf + adj(Hf))
    Ef, Vf = np.linalg.eigh(Hf)
    target = Ef[:, :n]

    weights = np.where(np.abs(target - ef) <= win_ev, 4.0, 1.0)
    weights = weights / weights.sum()

    nk = len(dev)
    W_same = np.zeros((nk, nw, nw), dtype=float)
    same_mask = np.zeros((nk, nw, nw), dtype=bool)
    proj_const = 0.0

    for k in range(nk):
        groups = group_bands(Ef[k], n, tol=GROUP_TOL_EV)
        for g in groups:
            w_g = float(weights[k, g].mean())
            proj_const += w_g * len(g)
            g_arr = np.asarray(g, dtype=int)
            W_same[k][np.ix_(g_arr, g_arr)] = w_g
            same_mask[k][np.ix_(g_arr, g_arr)] = True

    active_band = W_same.sum(axis=1) > 0
    active_diff = (~same_mask) & (active_band[:, :, None] | active_band[:, None, :])

    return dict(
        target_b0=target,
        weights=weights,
        Ef=Ef,
        Vf=Vf,
        Vfh=adj(Vf),
        W_same=W_same,
        active_diff=active_diff,
        proj_const=proj_const,
    )


def _proj_loss_and_grad(Ek, Vk, pref):
    """Exact smooth gauge-invariant band-group projector loss and eigenbasis gradient.

    Returns (None, None) if a trial step closes an active group boundary below 1e-4 eV
    so L-BFGS-B cleanly backtracks without encountering a band-crossing cusp.
    """
    Vfh = pref["Vfh"]
    W_same = pref["W_same"]
    active_diff = pref["active_diff"]

    dE = Ek[:, :, None] - Ek[:, None, :]
    if np.any(np.abs(dE[active_diff]) < 1e-4):
        return None, None

    O = Vfh @ Vk
    loss = float(pref["proj_const"] - np.sum(W_same * (O.real ** 2 + O.imag ** 2)))

    S = W_same * O.conj()
    M = S.swapaxes(-1, -2) @ O
    inv_dE = np.zeros_like(dE)
    inv_dE[active_diff] = 1.0 / dE[active_diff]
    T = -M * inv_dE
    G_eig = T + adj(T)
    G_eig = 0.5 * (G_eig + adj(G_eig))
    return loss, G_eig


def fit_c1_reg(r_cut, h_b0, dev, target_ao, weights, mu, maxiter=3000):
    """C1-reg: BAND_SCALE * [L_band(H) + mu * (1/nw) ||H - H_B0||_F^2]."""
    nw = h_b0.shape[1]
    n = target_ao.shape[1]
    basis = Hoppings(r_cut, nw)
    phase = np.exp(2j * np.pi * dev @ r_cut.T)
    phase_h = phase.conj().T
    x0 = basis.pack(h_b0)

    def objective(x):
        h_r = basis.unpack(x)
        Hk = (phase @ h_r.reshape(len(r_cut), -1)).reshape(len(dev), nw, nw)
        Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)
        diff = Ek[:, :n] - target_ao
        l_band = float(np.sum(weights * (diff ** 2)))
        Vt = Vk[:, :, :n]
        Gk = (Vt * (2.0 * weights * diff)[:, None, :]) @ adj(Vt)
        B_h = (phase_h @ Gk.reshape(len(dev), -1)).reshape(len(r_cut), nw, nw)

        dh = h_r - h_b0
        l_reg = float(np.sum(dh.real ** 2 + dh.imag ** 2) / nw)
        B_h = B_h + (2.0 * mu / nw) * dh
        return BAND_SCALE * (l_band + mu * l_reg), BAND_SCALE * basis.gradient(B_h)

    res = minimize(
        objective, x0, jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-13, gtol=1e-7),
    )
    return basis.unpack(res.x), res


def fit_j1(r_cut, h_b0, dev, target_ao, pref, lam, maxiter=3000):
    """J1: BAND_SCALE * [L_band(H) + lam * L_proj(H)]."""
    nw = h_b0.shape[1]
    n = target_ao.shape[1]
    weights = pref["weights"]
    basis = Hoppings(r_cut, nw)
    phase = np.exp(2j * np.pi * dev @ r_cut.T)
    phase_h = phase.conj().T
    x0 = basis.pack(h_b0)

    def objective(x):
        h_r = basis.unpack(x)
        Hk = (phase @ h_r.reshape(len(r_cut), -1)).reshape(len(dev), nw, nw)
        Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)

        l_proj, G_proj_eig = _proj_loss_and_grad(Ek, Vk, pref)
        if l_proj is None:
            return 1e12, np.zeros_like(x)

        diff = Ek[:, :n] - target_ao
        l_band = float(np.sum(weights * (diff ** 2)))
        G_eig = lam * G_proj_eig
        G_eig[:, np.arange(n), np.arange(n)] += 2.0 * weights * diff
        Gk = Vk @ G_eig @ adj(Vk)
        Gk = 0.5 * (Gk + adj(Gk))
        B_h = (phase_h @ Gk.reshape(len(dev), -1)).reshape(len(r_cut), nw, nw)
        return BAND_SCALE * (l_band + lam * l_proj), BAND_SCALE * basis.gradient(B_h)

    res = minimize(
        objective, x0, jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-13, gtol=1e-7),
    )
    return basis.unpack(res.x), res


class J2JointFitter:
    """Exact-gradient joint (H(R), A_x(R), A_y(R)) optimizer combining:
      - Exact AO band MSE (meV^2, frontier-weighted Ef+-win_ev)
      - Untruncated B0 gauge-invariant band-group projector fidelity (lam * L_proj)
      - Exact AO optical transitions (window Ef+-win_ev, degenerate-shell summed)
      - Exact AO WYS occupied Berry curvature Omega_occ (including =0 anchor for graphene)
      - Gentle ridge anchor of A(R) toward truncated B0 A_b0r(R)
    """

    def __init__(self, r_cut, lat, dev, truth_dev, pref, nocc, A_b0r, is_graphene=False, *, h_basis=None, a_basis=None):
        self.r = r_cut
        self.lat = lat
        self.rcart = r_cut @ lat.T
        self.k = dev
        self.nk = len(dev)
        self.nw = A_b0r.shape[2]
        self.n = truth_dev["e_target"].shape[1]
        self.nocc = nocc
        self.pref = pref
        self.A_ref = A_b0r.copy()
        self.is_graphene = is_graphene

        self.h_basis = h_basis or MaskedHermitianBasis(r_cut, self.nw, None)
        self.a_basis = a_basis or MaskedHermitianBasis(r_cut, self.nw, None)

        self.phase = np.exp(2j * np.pi * (dev @ r_cut.T))
        self.phase_adj = self.phase.conj().T
        self.target = truth_dev["e_target"]
        self.w_band = pref["weights"]

        # Optical transitions (identical structure to JointP4Fitter)
        specs = truth_dev["specs"]
        offsets = []
        pos = 0
        for p_list in specs:
            offsets.append((pos, pos + 2 * len(p_list)))
            pos += 2 * len(p_list)

        self.single_k, self.single_m, self.single_n, self.single_ref = [], [], [], []
        self.multi_items = []
        all_refs = []
        for lk in range(self.nk):
            s0, s1 = offsets[lk]
            vals = truth_dev["opt_ref_flat"][s0:s1].reshape(-1, 2)
            for p_i, (gv, gc) in enumerate(specs[lk]):
                ref2 = vals[p_i]
                all_refs.append(ref2)
                if len(gv) == 1 and len(gc) == 1:
                    self.single_k.append(lk)
                    self.single_m.append(gv[0])
                    self.single_n.append(gc[0])
                    self.single_ref.append(ref2)
                else:
                    self.multi_items.append((lk, gv, gc, ref2))
        all_refs = np.array(all_refs, dtype=float)
        self.opt_denom = float(max(np.sum(all_refs ** 2), 1e-12))
        self.single_k = np.array(self.single_k, dtype=int)
        self.single_m = np.array(self.single_m, dtype=int)
        self.single_n = np.array(self.single_n, dtype=int)
        self.single_ref = np.array(self.single_ref, dtype=float) if len(self.single_ref) else np.zeros((0, 2))

        self.omega_ref = np.zeros(self.nk) if is_graphene else truth_dev["omega_occ"]
        # For graphene (exact zero curvature away from Dirac point), only use gapped dev points with fixed scale
        gaps_ref = self.target[:, nocc] - self.target[:, nocc - 1]
        self.om_safe_idx = np.where(gaps_ref > 0.05)[0]
        raw_om_denom = float(np.sum(self.omega_ref[self.om_safe_idx] ** 2))
        if is_graphene or raw_om_denom < 1e-6:
            # Anchor graphene Omega_occ to 0 with gentle scale (1 A^2 RMS -> loss = 1)
            self.omega_denom = float(len(self.om_safe_idx)) * 1.0
        else:
            self.omega_denom = raw_om_denom

    def pack(self, h_blocks, A_blocks):
        return np.r_[
            self.h_basis.pack(h_blocks),
            self.a_basis.pack(A_blocks[0]),
            self.a_basis.pack(A_blocks[1]),
        ]

    def unpack(self, x):
        nh = self.h_basis.n_params
        na = self.a_basis.n_params
        h = self.h_basis.unpack(x[:nh])
        A = np.stack([self.a_basis.unpack(x[nh:nh + na]), self.a_basis.unpack(x[nh + na:])], axis=0)
        return h, A

    def loss_and_grad(self, x, lam, alpha_geom=J2_ALPHA_GEOM, ridge_a=J2_RIDGE_A):
        h_blocks, A_blocks = self.unpack(x)
        nk, nw, n, nocc = self.nk, self.nw, self.n, self.nocc

        hk = (self.phase @ h_blocks.reshape(len(self.r), -1)).reshape(nk, nw, nw)
        hk = 0.5 * (hk + adj(hk))
        dhk = [
            (self.phase @ ((1j * self.rcart[:, axis])[:, None] * h_blocks.reshape(len(self.r), -1))).reshape(nk, nw, nw)
            for axis in range(2)
        ]
        ak = [
            (self.phase @ A_blocks[axis].reshape(len(self.r), -1)).reshape(nk, nw, nw)
            for axis in range(2)
        ]

        e, u = np.linalg.eigh(hk)
        u_adj = adj(u)

        # 0) Projector loss & crossing guard
        l_proj, G_proj_eig = _proj_loss_and_grad(e, u, self.pref)
        if l_proj is None:
            return 1e12, np.zeros_like(x)

        dh_eig = [u_adj @ d @ u for d in dhk]
        a_eig = [u_adj @ a @ u for a in ak]
        ediff = e[:, :, None] - e[:, None, :]

        # 1) Band loss (meV^2) + Projector loss (scaled by BAND_SCALE * lam)
        diff_e = e[:, :n] - self.target
        loss_band = float(BAND_SCALE * np.sum(self.w_band * (diff_e ** 2)))
        loss_proj = float(BAND_SCALE * lam * l_proj)
        g_e_diag = np.zeros((nk, nw), dtype=float)
        g_e_diag[:, :n] = 2.0 * BAND_SCALE * self.w_band * diff_e

        g_scale = 100.0 * alpha_geom

        # 2) Exact AO optical transitions loss & adjoints
        v_eig = [dh_eig[axis] + 1j * ediff * a_eig[axis] for axis in range(2)]
        loss_opt = 0.0
        M_eig = [np.zeros((nk, nw, nw), dtype=complex), np.zeros((nk, nw, nw), dtype=complex)]

        if len(self.single_k) > 0:
            for axis in range(2):
                v_s = v_eig[axis][self.single_k, self.single_m, self.single_n]
                s_val = v_s.real ** 2 + v_s.imag ** 2
                diff = s_val - self.single_ref[:, axis]
                loss_opt += float(np.sum(diff ** 2))
                w_val = ((2.0 * g_scale / self.opt_denom) * diff) * v_s
                M_eig[axis][self.single_k, self.single_m, self.single_n] = w_val
                M_eig[axis][self.single_k, self.single_n, self.single_m] = w_val.conj()

        for lk, gv, gc, ref2 in self.multi_items:
            idx_mesh = np.ix_(gv, gc)
            idx_mesh_t = np.ix_(gc, gv)
            for axis in range(2):
                v_sub = v_eig[axis][lk][idx_mesh]
                s_val = float(np.sum(v_sub.real ** 2 + v_sub.imag ** 2))
                diff = s_val - ref2[axis]
                loss_opt += diff ** 2
                w_sub = ((2.0 * g_scale / self.opt_denom) * diff) * v_sub
                M_eig[axis][lk][idx_mesh] += w_sub
                M_eig[axis][lk][idx_mesh_t] += w_sub.conj().T

        loss_opt = (g_scale / self.opt_denom) * loss_opt

        G_dH_eig = [M_eig[0].copy(), M_eig[1].copy()]
        G_A_eig = [-1j * ediff * M_eig[0], -1j * ediff * M_eig[1]]
        G_H_eig = (
            BAND_SCALE * lam * G_proj_eig
            + 1j * (a_eig[0] @ M_eig[0] - M_eig[0] @ a_eig[0] + a_eig[1] @ M_eig[1] - M_eig[1] @ a_eig[1])
        )
        comm_opt = (M_eig[0] @ v_eig[0] - v_eig[0] @ M_eig[0]) + (M_eig[1] @ v_eig[1] - v_eig[1] @ M_eig[1])

        # 3) Exact AO WYS Omega_occ loss & adjoints (over om_safe_idx)
        loss_omega = 0.0
        G_AR = [np.zeros_like(A_blocks[0]), np.zeros_like(A_blocks[1])]
        comm_om = np.zeros((nk, nw, nw), dtype=complex)

        si = self.om_safe_idx
        if len(si) > 0:
            w_curl = (
                (1j * self.rcart[:, 0])[:, None, None] * A_blocks[1]
                - (1j * self.rcart[:, 1])[:, None, None] * A_blocks[0]
            )
            curl_k_s = (self.phase[si] @ w_curl.reshape(len(self.r), -1)).reshape(len(si), nw, nw)
            curl_eig_s = u_adj[si] @ curl_k_s @ u[si]

            gaps = e[si, :nocc, None] - e[si, None, nocc:]
            if np.any(np.abs(gaps) < 1e-4):
                return 1e12, np.zeros_like(x)
            dx = dh_eig[0][si, :nocc, nocc:] / gaps
            dy = dh_eig[1][si, :nocc, nocc:] / gaps
            ax_oe = a_eig[0][si, :nocc, nocc:]
            ay_oe = a_eig[1][si, :nocc, nocc:]

            tr_curl = np.trace(curl_eig_s[:, :nocc, :nocc], axis1=-2, axis2=-1).real
            mixed = 2.0 * (dx * ay_oe.conj() - dy * ax_oe.conj()).real
            intrinsic = -2.0 * (dx * dy.conj()).imag
            omega = tr_curl + (mixed + intrinsic).sum(axis=(-1, -2))

            diff_om = omega - self.omega_ref[si]
            loss_omega = (g_scale / self.omega_denom) * float(np.sum(diff_om ** 2))
            s_k = (2.0 * g_scale / self.omega_denom) * diff_om

            occ_s = u[si, :, :nocc]
            P_s = occ_s @ adj(occ_s)
            sP_R = (self.phase_adj[:, si] @ (s_k[:, None, None] * P_s).reshape(len(si), -1)).reshape(len(self.r), nw, nw)
            G_AR[0] += (1j * self.rcart[:, 1])[:, None, None] * sP_R
            G_AR[1] += (-1j * self.rcart[:, 0])[:, None, None] * sP_R

            Y_x = np.zeros((len(si), nw, nw), dtype=complex)
            Y_y = np.zeros((len(si), nw, nw), dtype=complex)
            Y_x[:, :nocc, nocc:] = -s_k[:, None, None] * dy
            Y_x[:, nocc:, :nocc] = (-s_k[:, None, None] * dy).conj().swapaxes(-1, -2)
            Y_y[:, :nocc, nocc:] = s_k[:, None, None] * dx
            Y_y[:, nocc:, :nocc] = (s_k[:, None, None] * dx).conj().swapaxes(-1, -2)
            G_A_eig[0][si] += Y_x
            G_A_eig[1][si] += Y_y

            xi_x = s_k[:, None, None] * (ay_oe - 1j * dy)
            xi_y = s_k[:, None, None] * (-ax_oe + 1j * dx)
            W_x = np.zeros((len(si), nw, nw), dtype=complex)
            W_y = np.zeros((len(si), nw, nw), dtype=complex)
            wx_oe = xi_x / gaps
            wy_oe = xi_y / gaps
            W_x[:, :nocc, nocc:] = wx_oe
            W_x[:, nocc:, :nocc] = wx_oe.conj().swapaxes(-1, -2)
            W_y[:, :nocc, nocc:] = wy_oe
            W_y[:, nocc:, :nocc] = wy_oe.conj().swapaxes(-1, -2)
            G_dH_eig[0][si] += W_x
            G_dH_eig[1][si] += W_y

            de_term = -2.0 * (wx_oe.conj() * dx + wy_oe.conj() * dy).real
            g_e_diag[si, :nocc] += de_term.sum(axis=-1)
            g_e_diag[si, nocc:] -= de_term.sum(axis=-2)

            M_curl = np.zeros((len(si), nw, nw), dtype=complex)
            M_curl[:, np.arange(nocc), np.arange(nocc)] = s_k[:, None]
            comm_om[si] = (
                (M_curl @ curl_eig_s - curl_eig_s @ M_curl)
                + (W_x @ dh_eig[0][si] - dh_eig[0][si] @ W_x)
                + (W_y @ dh_eig[1][si] - dh_eig[1][si] @ W_y)
                + (Y_x @ a_eig[0][si] - a_eig[0][si] @ Y_x)
                + (Y_y @ a_eig[1][si] - a_eig[1][si] @ Y_y)
            )

        comm_tot = comm_opt + comm_om
        safe_ediff = np.abs(ediff) > 1e-6
        Q_eig = np.zeros_like(comm_tot)
        Q_eig[safe_ediff] = comm_tot[safe_ediff] / ediff[safe_ediff]

        G_H_eig += Q_eig
        G_H_eig[:, np.arange(nw), np.arange(nw)] += g_e_diag

        G_Hk = u @ G_H_eig @ u_adj
        G_dHk = [u @ G_dH_eig[axis] @ u_adj for axis in range(2)]
        G_Ak = [u @ G_A_eig[axis] @ u_adj for axis in range(2)]

        G_HR = (self.phase_adj @ G_Hk.reshape(nk, -1)).reshape(len(self.r), nw, nw)
        for axis in range(2):
            G_HR += (-1j * self.rcart[:, axis])[:, None, None] * (
                self.phase_adj @ G_dHk[axis].reshape(nk, -1)
            ).reshape(len(self.r), nw, nw)
            G_AR[axis] += (self.phase_adj @ G_Ak[axis].reshape(nk, -1)).reshape(len(self.r), nw, nw)

        # 4) Gentle ridge anchor of A(R) toward truncated B0 A_b0r(R)
        loss_ridge = 0.0
        if ridge_a > 0.0:
            dA = A_blocks - self.A_ref
            loss_ridge = float(g_scale * ridge_a * np.sum(dA.real ** 2 + dA.imag ** 2))
            G_AR[0] += 2.0 * g_scale * ridge_a * dA[0]
            G_AR[1] += 2.0 * g_scale * ridge_a * dA[1]

        grad_x = np.r_[
            self.h_basis.gradient(G_HR),
            self.a_basis.gradient(G_AR[0]),
            self.a_basis.gradient(G_AR[1]),
        ]
        return loss_band + loss_proj + loss_opt + loss_omega + loss_ridge, grad_x

    def fit(self, h_init, A_init, lam, alpha_geom=J2_ALPHA_GEOM, ridge_a=J2_RIDGE_A, maxiter=1500):
        x0 = self.pack(h_init, A_init)
        res = minimize(
            self.loss_and_grad,
            x0,
            args=(lam, alpha_geom, ridge_a),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-13, gtol=1e-7),
        )
        h_opt, A_opt = self.unpack(res.x)
        return h_opt, A_opt, res


def extract_atom_centered_A_b0r(ao, tau_ao, base, mesh, r_cut):
    """Fallback atom-centered B0 position operator (for MoS2/GaS), shape (2, nR, nw, nw)."""
    _, r_w_full, _ = build_b0_position_operators(ao, tau_ao, base, mesh)
    model = Model(base, mesh=mesh)
    rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(model.r)}
    rw_cut = np.stack([r_w_full[rmap[tuple(int(x) for x in rv)]] for rv in r_cut])
    rw_cut = symmetrize_r_op(r_cut, rw_cut)
    return np.stack([rw_cut[:, 0], rw_cut[:, 1]], axis=0)


def fit_local_p_arms(ao, base, conn, r_cut, h_c1, h_b0, k_dev, truth_dev, nocc, is_graphene):
    """Run P0-P4 locally (identical protocol to restart-e5b) when restart-e5b model file is missing."""
    b0_info = extract_b0_and_masks(ao, base, conn, r_cut)
    nw = h_c1.shape[1]

    rng_split = np.random.default_rng(2026120600)
    perm = rng_split.permutation(len(k_dev))
    n_hold = len(k_dev) // 5
    hold_idx = np.sort(perm[:n_hold])
    train_idx = np.sort(perm[n_hold:])

    basis_p1 = MaskedHermitianBasis(r_cut, nw, b0_info["mask_p1"])
    basis_p2 = MaskedHermitianBasis(r_cut, nw, b0_info["mask_p2"])
    basis_p3s = MaskedHermitianBasis(r_cut, nw, b0_info["mask_p3s"])
    basis_p3f = MaskedHermitianBasis(r_cut, nw, b0_info["mask_p3f"])
    basis_h = MaskedHermitianBasis(r_cut, nw, None)

    out = {}
    out["P0"] = (h_c1, b0_info["A_p0"])

    # P1
    f_p1 = FixedHFitter(r_cut, ao.lat, h_c1, k_dev, truth_dev, nocc, basis_p1, b0_info["A_p0"], is_graphene=is_graphene)
    x0_p1 = f_p1.pack_A(b0_info["A_p0"])
    best_p1 = None
    for ri in range(3):
        xi = x0_p1 if ri == 0 else x0_p1 + np.random.default_rng(100 + ri).normal(0, 0.05, len(x0_p1))
        A_try, res_try = f_p1.fit(xi, lam=0.0, maxiter=2000)
        if best_p1 is None or res_try.fun < best_p1[1].fun:
            best_p1 = (A_try, res_try)
    A_p1 = best_p1[0]
    out["P1"] = (h_c1, A_p1)

    # P2
    f_p2 = FixedHFitter(r_cut, ao.lat, h_c1, k_dev, truth_dev, nocc, basis_p2, A_p1, is_graphene=is_graphene)
    A_p2, _ = f_p2.fit(f_p2.pack_A(A_p1), lam=0.0, maxiter=2000)
    out["P2"] = (h_c1, A_p2)

    # P3-short & P3-full with 80/20 dev holdout ridge selection
    ridge_grid = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    p3_res = {}
    for pname, basis_p3, init_A in [("P3-short", basis_p3s, A_p2), ("P3-full", basis_p3f, A_p2)]:
        f_tr = FixedHFitter(r_cut, ao.lat, h_c1, k_dev, truth_dev, nocc, basis_p3, A_p2, is_graphene=is_graphene, k_idx=train_idx)
        f_ho = FixedHFitter(r_cut, ao.lat, h_c1, k_dev, truth_dev, nocc, basis_p3, A_p2, is_graphene=is_graphene, k_idx=hold_idx)
        x_init = f_tr.pack_A(init_A)
        best_lam, best_ho = 0.0, 1e30
        for lam_r in ridge_grid:
            A_tr, _ = f_tr.fit(x_init, lam=lam_r, maxiter=1000)
            ho_val = f_ho.eval_geom_loss(f_ho.pack_A(A_tr))
            if ho_val < best_ho:
                best_ho = ho_val
                best_lam = lam_r
        f_full = FixedHFitter(r_cut, ao.lat, h_c1, k_dev, truth_dev, nocc, basis_p3, A_p2, is_graphene=is_graphene)
        A_p3, _ = f_full.fit(f_full.pack_A(init_A), lam=best_lam, maxiter=2000)
        out[pname] = (h_c1, A_p3)
        p3_res[pname] = (best_ho, best_lam, basis_p3, A_p3)

    best_p3_name = min(p3_res, key=lambda k: p3_res[k][0])
    _, best_lam, best_basis, best_A_p3 = p3_res[best_p3_name]

    # P4 (joint H + A_p3 without L_proj)
    f_p4 = JointP4Fitter(r_cut, ao.lat, k_dev, truth_dev, ao.ef, nocc, basis_h, best_basis, A_p2, is_graphene=is_graphene)
    h_p4, A_p4, _ = f_p4.fit(h_c1, best_A_p3, alpha_geom=0.2, lam=best_lam, maxiter=1500)
    out["P4"] = (h_p4, A_p4)
    return out


def compute_dev_score(material, r_cut, lat, h_blocks, A_blocks, dev, truth_dev, n, nocc, band_rel, ef):
    """Strictly dev-only metrics against exact AO truth for hyperparameter selection."""
    res = eval_model_wys(r_cut, lat, h_blocks, A_blocks, dev, n, nocc, band_rel, truth_dev["specs"])
    b_rms = rms(res["e"][:, :n] - truth_dev["e_target"], truth_dev["e_target"], ef)
    v2_err = error_stats(res["vcv_sq"][truth_dev["v2_mask"]], truth_dev["vcv_sq"][truth_dev["v2_mask"]])["rel_rms_pct"]
    opt_win_err = error_stats(res["opt_flat"], truth_dev["opt_ref_flat"])["rel_rms_pct"]
    if material in NON_CENTRO:
        om_err = error_stats(res["omega_band"][truth_dev["band_mask"]], truth_dev["omega_band"][truth_dev["band_mask"]])["rel_rms_pct"]
        om_occ_err = error_stats(res["omega_occ"], truth_dev["omega_occ"])["rel_rms_pct"]
        geom_score = (om_err + v2_err + om_occ_err) / 3.0
    else:
        om_err = float("nan")
        om_occ_err = float(np.sqrt(np.mean(res["omega_occ"] ** 2)))
        geom_score = 0.5 * (v2_err + opt_win_err)
    return dict(
        dev_band_all_meV=float(b_rms[0]),
        dev_band_Ef2_meV=float(b_rms[1]) if b_rms[1] is not None else None,
        dev_om_pct=float(om_err),
        dev_om_occ_pct=float(om_occ_err),
        dev_v2_pct=float(v2_err),
        dev_opt_win_pct=float(opt_win_err),
        dev_geom_score=float(geom_score),
    )


def pick_dev_selected(candidates, c1o_dev_band_meV):
    cap = max(1.5, 2.0 * c1o_dev_band_meV)
    feasible = [c for c in candidates if c["dev_stats"]["dev_band_all_meV"] <= cap]
    pool = feasible if feasible else [min(candidates, key=lambda c: c["dev_stats"]["dev_band_all_meV"])]
    return min(pool, key=lambda c: c["dev_stats"]["dev_geom_score"])


def projector_fd_omega_occ_ao(ao, conn, k, off, nocc, eps=1e-5):
    """Formula-independent gauge-invariant projector FD Omega_occ for AO truth."""
    shifts = np.linalg.solve(
        ao.B, (eps * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])).T
    ).T
    k5 = (k[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    ht5, _, al5 = ao_lowdin_quantities(ao, conn, k5)
    nk = len(k)
    nao = ht5.shape[-1]
    ht5 = ht5.reshape(nk, 5, nao, nao)
    ax5 = al5[0].reshape(nk, 5, nao, nao)
    ay5 = al5[1].reshape(nk, 5, nao, nao)
    idx_occ = np.arange(off, off + nocc)
    out = np.zeros(nk)
    for ki in range(nk):
        P = []
        for s in range(5):
            _, u = np.linalg.eigh(ht5[ki, s])
            uo = u[:, idx_occ]
            P.append(uo @ uo.conj().T)
        p0 = P[0]
        px = (P[1] - P[2]) / (2 * eps)
        py = (P[3] - P[4]) / (2 * eps)
        curl = (ay5[ki, 1] - ay5[ki, 2]) / (2 * eps) - (ax5[ki, 3] - ax5[ki, 4]) / (2 * eps)
        out[ki] = np.trace(p0 @ curl + px @ ay5[ki, 0] - py @ ax5[ki, 0] + 1j * p0 @ (px @ py - py @ px)).real
    return out


def projector_fd_omega_occ_model(r_int, lat, B, h_blocks, A_blocks, k, nocc, eps=1e-5):
    """Formula-independent gauge-invariant projector FD Omega_occ for Wannier model."""
    shifts = np.linalg.solve(
        B, (eps * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])).T
    ).T
    k5 = (k[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    nk = len(k)
    nw = h_blocks.shape[-1]
    hk5 = fourier(r_int, h_blocks, k5).reshape(nk, 5, nw, nw)
    ax5 = fourier(r_int, A_blocks[0], k5).reshape(nk, 5, nw, nw)
    ay5 = fourier(r_int, A_blocks[1], k5).reshape(nk, 5, nw, nw)
    out = np.zeros(nk)
    for ki in range(nk):
        P = []
        for s in range(5):
            _, u = np.linalg.eigh(0.5 * (hk5[ki, s] + hk5[ki, s].conj().T))
            uo = u[:, :nocc]
            P.append(uo @ uo.conj().T)
        p0 = P[0]
        px = (P[1] - P[2]) / (2 * eps)
        py = (P[3] - P[4]) / (2 * eps)
        curl = (ay5[ki, 1] - ay5[ki, 2]) / (2 * eps) - (ax5[ki, 3] - ax5[ki, 4]) / (2 * eps)
        out[ki] = np.trace(p0 @ curl + px @ ay5[ki, 0] - py @ ax5[ki, 0] + 1j * p0 @ (px @ py - py @ px)).real
    return out


def run_self_checks():
    """Run (1) FD gradient checks on hBN & InSe, (2) hBN projector-FD check on AO truth & J2,
    (3) dev-only 80/20 holdout & convergence check on hBN s1 and InSe s1."""
    root = Path(os.environ["AW_DATA"])
    e4 = root / "restart-e4"
    dev = dev_kpoints()
    rng = np.random.default_rng(77)

    for mat, shell in [("hBN", 1), ("InSe", 1)]:
        src = root / "l7-dual-36mat-20261201/runs" / mat
        ao = AO(json.loads((src / "run.json").read_text())["inputs"])
        tau_ao = get_tau_ao(ao)
        n, off, nw = capacity(mat)
        base = src / "all_target"
        mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
        model_b0 = Model(base, mesh=mesh)
        conn = native_ao_conn_blocks(ao)

        c1_dir = e4 / "fits" / mat / str(shell) / "C1o"
        c1_meta = json.loads((c1_dir / "comparison.json").read_text())
        with np.load(c1_dir / f"{c1_meta['selected']['seed']}.npz") as f:
            r_cut = f["r"]
        b0_rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(model_b0.r)}
        h_b0 = np.stack([model_b0.h[b0_rmap[tuple(int(x) for x in rv)]] for rv in r_cut])
        b0_info = extract_b0_and_masks(ao, base, conn, r_cut)
        A_b0r = b0_info["A_b0r"]

        # 64-pt dev subset for fast exact gradient check
        dev_sub = dev[::9]
        nocc = int(np.median((ao.bands(dev_sub[:16]) < ao.ef).sum(axis=1) - off))
        e_probe = ao.bands(dev_sub[:16])[:, off:off + n]
        win_ev = get_win_ev(e_probe, ao.ef)
        band_rel = np.where((np.abs(e_probe - ao.ef) <= win_ev).any(axis=0))[0].tolist()
        if not band_rel:
            band_rel = list(range(n))
        truth_sub = eval_ao_truth_full(ao, conn, tau_ao, dev_sub, off, n, nocc, band_rel, win_ev)
        pref_sub = build_dev_projector_ref(model_b0, dev_sub, n, nw, ao.ef, win_ev)
        j2_sub = J2JointFitter(r_cut, ao.lat, dev_sub, truth_sub, pref_sub, nocc, A_b0r, is_graphene=False)

        x0 = j2_sub.pack(h_b0, A_b0r)
        x_test = x0 + rng.normal(0, 1e-3, len(x0))
        f0, g0 = j2_sub.loss_and_grad(x_test, lam=1e-2)
        nh = j2_sub.h_basis.n_params
        na = j2_sub.a_basis.n_params
        for label, lo, hi in [("J2-all", 0, len(x0)), ("J2-H", 0, nh), ("J2-Ax", nh, nh + na), ("J2-Ay", nh + na, len(x0))]:
            max_rel = 0.0
            for _ in range(6):
                d = np.zeros_like(x_test)
                dv = rng.normal(0, 1.0, hi - lo)
                dv /= np.linalg.norm(dv)
                d[lo:hi] = dv
                fp, _ = j2_sub.loss_and_grad(x_test + 1e-6 * d, lam=1e-2)
                fm, _ = j2_sub.loss_and_grad(x_test - 1e-6 * d, lam=1e-2)
                fd = (fp - fm) / 2e-6
                an = float(np.dot(g0, d))
                max_rel = max(max_rel, abs(fd - an) / max(abs(fd), abs(an), 1e-12))
            print(f"[GRAD CHECK] {mat:5s} s{shell} {label:7s}: max_rel_err={max_rel:.3e}", flush=True)
            assert max_rel < 1e-5, f"Grad check failed: {mat} {label} {max_rel}"

        # Full dev check for J1 & J2 convergence + hBN projector-FD verification
        truth_dev = eval_ao_truth_full(ao, conn, tau_ao, dev, off, n, nocc, band_rel, win_ev)
        pref_dev = build_dev_projector_ref(model_b0, dev, n, nw, ao.ef, win_ev)
        j2_dev = J2JointFitter(r_cut, ao.lat, dev, truth_dev, pref_dev, nocc, A_b0r, is_graphene=False)
        for lam in (1e-2, 1e-1):
            h_j1, r1 = fit_j1(r_cut, h_b0, dev, truth_dev["e_target"], pref_dev, lam, maxiter=400)
            h_j2, A_j2, r2 = j2_dev.fit(h_j1, A_b0r, lam, maxiter=300)
            s1 = compute_dev_score(mat, r_cut, ao.lat, h_j1, A_b0r, dev, truth_dev, n, nocc, band_rel, ao.ef)
            s2 = compute_dev_score(mat, r_cut, ao.lat, h_j2, A_j2, dev, truth_dev, n, nocc, band_rel, ao.ef)
            print(
                f"[DEV CHECK] {mat:5s} s{shell} lam={lam:g} | "
                f"J1(nit={r1.nit:3d}): band={s1['dev_band_all_meV']:.3f} om={s1['dev_om_pct']:.2f}% om_o={s1['dev_om_occ_pct']:.2f}% v2={s1['dev_v2_pct']:.2f}% | "
                f"J2(nit={r2.nit:3d}): band={s2['dev_band_all_meV']:.3f} om={s2['dev_om_pct']:.2f}% om_o={s2['dev_om_occ_pct']:.2f}% v2={s2['dev_v2_pct']:.2f}%",
                flush=True,
            )
            if mat == "hBN" and lam == 1e-2:
                # Gauge-invariant projector FD check on 32 dev points for AO truth and fitted J2!
                k_chk = dev[::18]
                om_ao_wys = truth_dev["omega_occ"][::18]
                om_ao_pfd = projector_fd_omega_occ_ao(ao, conn, k_chk, off, nocc)
                rel_ao = error_stats(om_ao_wys, om_ao_pfd)["rel_rms_pct"]
                res_j2_chk = eval_model_wys(r_cut, ao.lat, h_j2, A_j2, k_chk, n, nocc, band_rel, truth_dev["specs"][:len(k_chk)])
                om_j2_pfd = projector_fd_omega_occ_model(r_cut, ao.lat, ao.B, h_j2, A_j2, k_chk, nocc)
                rel_j2 = error_stats(res_j2_chk["omega_occ"], om_j2_pfd)["rel_rms_pct"]
                print(
                    f"[hBN PROJ-FD VERIFY] AO |WYS-ProjFD| relRMS={rel_ao:.3e}% (max={np.max(np.abs(om_ao_wys-om_ao_pfd)):.3e}); "
                    f"J2 |WYS-ProjFD| relRMS={rel_j2:.3e}% (max={np.max(np.abs(res_j2_chk['omega_occ']-om_j2_pfd)):.3e})",
                    flush=True,
                )
                assert rel_ao < 1e-5 and rel_j2 < 1e-5
    print("ALL SELF-CHECKS PASSED!", flush=True)


def run_material_shell(material, shell, final_kpts_path, save_dir, fill_missing_p=True):
    t0 = time.monotonic()
    root = Path(os.environ["AW_DATA"])
    e4 = root / "restart-e4"
    e5b_dir = root / "restart-e5b"
    src = root / "l7-dual-36mat-20261201/runs" / material
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    tau_ao = get_tau_ao(ao)
    n, off, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model_b0 = Model(base, mesh=mesh)

    use_olppo = material in OLPPO_MATS
    is_graphene = material == "graphene"
    conn = native_ao_conn_blocks(ao) if use_olppo else None

    # Load selected C1o & C1n from E4a
    c1o_dir = e4 / "fits" / material / str(shell) / "C1o"
    c1o_meta = json.loads((c1o_dir / "comparison.json").read_text())
    c1o_dev_band = float(c1o_meta["selected"]["rms"][0])
    radius_A = float(c1o_meta["radius_A"])
    with np.load(c1o_dir / f"{c1o_meta['selected']['seed']}.npz") as f:
        r_cut = f["r"]
        h_c1o = f["h"]

    c1n_dir = e4 / "fits" / material / str(shell) / "C1n"
    c1n_meta = json.loads((c1n_dir / "comparison.json").read_text())
    with np.load(c1n_dir / f"{c1n_meta['selected']['seed']}.npz") as f:
        r_c1n = f["r"]
        h_c1n = f["h"]
        s_c1n = f["s"]
    assert np.array_equal(r_cut, r_c1n)

    b0_rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(model_b0.r)}
    h_b0 = np.stack([model_b0.h[b0_rmap[tuple(int(x) for x in rv)]] for rv in r_cut])

    if use_olppo:
        b0_info = extract_b0_and_masks(ao, base, conn, r_cut)
        A_b0r = b0_info["A_b0r"]
    else:
        A_b0r = extract_atom_centered_A_b0r(ao, tau_ao, base, mesh, r_cut)

    dev = dev_kpoints()
    k_final = np.load(final_kpts_path)
    assert k_final.shape == (512, 3)

    # Determine nocc, win_ev, band_rel strictly from dev AO eigenvalues (no test peek!)
    ev_dev = ao.bands(dev)[:, off:off + n]
    nocc = int(np.median((ao.bands(dev[:64]) < ao.ef).sum(axis=1) - off))
    win_ev = get_win_ev(ev_dev, ao.ef)
    win_label = f"Ef+-{win_ev:g}eV"
    band_rel = np.where((np.abs(ev_dev - ao.ef) <= win_ev).any(axis=0))[0].tolist()
    if not band_rel:
        band_rel = list(range(n))

    print(f"[{material:8s} s{shell}] olppo={use_olppo} n={n} nw={nw} nocc={nocc} win={win_label} nR={len(r_cut)}", flush=True)

    # 1) Dev AO truth & untruncated B0 projector ref
    truth_dev = eval_ao_truth_full(
        ao, conn, tau_ao, dev, off, n, nocc, band_rel, win_ev, is_graphene=is_graphene, compute_omega=True
    )
    pref_dev = build_dev_projector_ref(model_b0, dev, n, nw, ao.ef, win_ev)
    j2_fitter = J2JointFitter(r_cut, ao.lat, dev, truth_dev, pref_dev, nocc, A_b0r, is_graphene=is_graphene)

    arm_models = {}  # name -> (h, A, s_or_None, meta)
    meta_records = []

    arm_models["B0-rfull"] = (h_b0, A_b0r, None, dict(arm="B0-rfull"))
    arm_models["C1o+r"] = (h_c1o, A_b0r, None, dict(arm="C1o+r"))
    arm_models["C1n+r"] = (h_c1n, A_b0r, s_c1n, dict(arm="C1n+r"))

    # 2) C1-reg sweep (dev-only)
    c1reg_cands = []
    for mu in MU_SWEEP:
        tf = time.monotonic()
        h_reg, res = fit_c1_reg(r_cut, h_b0, dev, truth_dev["e_target"], pref_dev["weights"], mu)
        dt = time.monotonic() - tf
        dstat = compute_dev_score(material, r_cut, ao.lat, h_reg, A_b0r, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"C1-reg-mu{mu:g}"
        fmeta = dict(material=material, shell=shell, olppo=use_olppo, arm="C1-reg", tag=tag, hp=mu,
                     steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2), dev_stats=dstat)
        c1reg_cands.append(dict(tag=tag, h=h_reg, A=A_b0r, dev_stats=dstat, meta=fmeta))
        arm_models[tag] = (h_reg, A_b0r, None, fmeta)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} nit={res.nit:4d} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om={dstat['dev_om_pct']:.2f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_reg = pick_dev_selected(c1reg_cands, c1o_dev_band)
    arm_models["C1-reg-sel"] = (sel_reg["h"], sel_reg["A"], None, {**sel_reg["meta"], "selected_from": sel_reg["tag"]})

    # 3) J1 sweep (dev-only)
    j1_cands = []
    j1_h_by_lam = {}
    for lam in LAM_SWEEP:
        tf = time.monotonic()
        h_j1, res = fit_j1(r_cut, h_b0, dev, truth_dev["e_target"], pref_dev, lam)
        dt = time.monotonic() - tf
        dstat = compute_dev_score(material, r_cut, ao.lat, h_j1, A_b0r, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"J1-lam{lam:g}"
        fmeta = dict(material=material, shell=shell, olppo=use_olppo, arm="J1", tag=tag, hp=lam,
                     steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2), dev_stats=dstat)
        j1_cands.append(dict(tag=tag, h=h_j1, A=A_b0r, dev_stats=dstat, meta=fmeta))
        j1_h_by_lam[lam] = h_j1
        arm_models[tag] = (h_j1, A_b0r, None, fmeta)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} nit={res.nit:4d} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om={dstat['dev_om_pct']:.2f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_j1 = pick_dev_selected(j1_cands, c1o_dev_band)
    arm_models["J1-sel"] = (sel_j1["h"], sel_j1["A"], None, {**sel_j1["meta"], "selected_from": sel_j1["tag"]})

    # 4) J2 sweep (dev-only, warm-started from J1(lam) and truncated B0 A_b0r)
    j2_cands = []
    for lam in LAM_SWEEP:
        tf = time.monotonic()
        h_j2, A_j2, res = j2_fitter.fit(j1_h_by_lam[lam], A_b0r, lam)
        dt = time.monotonic() - tf
        dstat = compute_dev_score(material, r_cut, ao.lat, h_j2, A_j2, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"J2-lam{lam:g}"
        fmeta = dict(material=material, shell=shell, olppo=use_olppo, arm="J2", tag=tag, hp=lam,
                     steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2), dev_stats=dstat)
        j2_cands.append(dict(tag=tag, h=h_j2, A=A_j2, dev_stats=dstat, meta=fmeta))
        arm_models[tag] = (h_j2, A_j2, None, fmeta)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} nit={res.nit:4d} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om={dstat['dev_om_pct']:.2f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_j2 = pick_dev_selected(j2_cands, c1o_dev_band)
    arm_models["J2-sel"] = (sel_j2["h"], sel_j2["A"], None, {**sel_j2["meta"], "selected_from": sel_j2["tag"]})

    # 5) Load restart-e5b P0-P4 models read-only if present (or run locally for missing OLPpo material e.g. WS2)
    p_source = "none"
    if use_olppo:
        p_npz = e5b_dir / "models" / f"{material}_s{shell}.npz"
        if p_npz.exists():
            p_source = f"restart-e5b/{p_npz.name}"
            with np.load(p_npz) as pf:
                assert np.array_equal(pf["r"], r_cut), f"r_cut mismatch in {p_npz}"
                h_p0 = pf["H_P0"]
                h_p4 = pf["H_P4"]
                for pname, key, hm in [
                    ("P0", "A_P0", h_p0),
                    ("P1", "A_P1", h_p0),
                    ("P2", "A_P2", h_p0),
                    ("P3-short", "A_P3_short", h_p0),
                    ("P3-full", "A_P3_full", h_p0),
                    ("P4", "A_P4", h_p4),
                ]:
                    if key in pf:
                        arm_models[pname] = (hm, pf[key], None, dict(arm=pname, source=p_source))
        elif fill_missing_p:
            p_source = "local-fallback"
            print(f"  [{material:8s} s{shell}] restart-e5b model missing -> running P0-P4 locally into restart-s2", flush=True)
            local_p = fit_local_p_arms(ao, base, conn, r_cut, h_c1o, h_b0, dev, truth_dev, nocc, is_graphene)
            p_save = Path(save_dir) / "p_models_local"
            p_save.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                p_save / f"{material}_s{shell}.npz",
                r=r_cut,
                H_P0=h_c1o,
                H_P4=local_p["P4"][0],
                A_P0=local_p["P0"][1],
                A_P1=local_p["P1"][1],
                A_P2=local_p["P2"][1],
                A_P3_short=local_p["P3-short"][1],
                A_P3_full=local_p["P3-full"][1],
                A_P4=local_p["P4"][1],
            )
            for pname, (hm, Am) in local_p.items():
                arm_models[pname] = (hm, Am, None, dict(arm=pname, source=p_source))

    # Save fitted s2 models
    if save_dir is not None:
        mdir = Path(save_dir) / material / str(shell)
        mdir.mkdir(parents=True, exist_ok=True)
        for tag in ("C1-reg-sel", "J1-sel", "J2-sel"):
            hm, Am, _, _ = arm_models[tag]
            np.savez_compressed(mdir / f"{tag}.npz", r=r_cut, h=hm, A=Am)

    # 6) hBN gauge-invariant projector FD verification on final_kpts subset (AO truth & J2-sel)
    hbn_fd_verify = None
    if material == "hBN":
        k_sub = k_final[:32]
        om_ao_pfd = projector_fd_omega_occ_ao(ao, conn, k_sub, off, nocc)
        hm_j2, Am_j2, _, _ = arm_models["J2-sel"]
        om_j2_pfd = projector_fd_omega_occ_model(r_cut, ao.lat, ao.B, hm_j2, Am_j2, k_sub, nocc)
        hbn_fd_verify = (om_ao_pfd, om_j2_pfd)

    # 7) STRICTLY ONCE-ONLY FINAL EVALUATION on shared independent final_kpts.npy (512 pts)
    truth_final = eval_ao_truth_full(
        ao, conn, tau_ao, k_final, off, n, nocc, band_rel, win_ev, is_graphene=is_graphene, compute_omega=True
    )

    rows = []
    for arm_name, (hm, Am, sm, _) in arm_models.items():
        res = eval_model_wys(r_cut, ao.lat, hm, Am, k_final, n, nocc, band_rel, truth_final["specs"], s_blocks=sm)
        b_rms = rms(res["e"][:, :n] - truth_final["e_target"], truth_final["e_target"], ao.ef)
        ghost = int(((res["e"] <= truth_final["e_target"][:, -1:] - 0.05).sum(axis=1) > n).sum())

        if hbn_fd_verify is not None and arm_name == "J2-sel":
            om_ao_pfd, om_j2_pfd = hbn_fd_verify
            rel_ao = error_stats(truth_final["omega_occ"][:32], om_ao_pfd)["rel_rms_pct"]
            rel_j2 = error_stats(res["omega_occ"][:32], om_j2_pfd)["rel_rms_pct"]
            print(f"  [hBN s{shell} FINAL PROJ-FD] AO relRMS={rel_ao:.3e}%, J2-sel relRMS={rel_j2:.3e}%", flush=True)
            meta_records.append(dict(material=material, shell=shell, hbn_proj_fd_ao_pct=rel_ao, hbn_proj_fd_j2_pct=rel_j2))

        quants = [
            ("v2_cv", res["vcv_sq"][truth_final["v2_mask"]], truth_final["vcv_sq"][truth_final["v2_mask"]], "vbm_cbm", truth_final["n_excl_v2"]),
            ("v2_win", res["opt_flat"], truth_final["opt_ref_flat"], win_label, 0),
            ("tr_g", res["trg_band"][truth_final["band_mask"]], truth_final["trg_band"][truth_final["band_mask"]], win_label, truth_final["n_excl_band"]),
            ("tr_g_occ", res["trg_occ"], truth_final["trg_occ"], "occ_all512", 0),
        ]
        if material in NON_CENTRO:
            quants.insert(0, ("omega", res["omega_band"][truth_final["band_mask"]], truth_final["omega_band"][truth_final["band_mask"]], win_label, truth_final["n_excl_band"]))
            quants.insert(3, ("omega_occ", res["omega_occ"], truth_final["omega_occ"], "occ_all512", 0))
        else:
            # Graphene: report absolute RMS of omega_occ (truth=0) in rel_rms_pct=-1, ref_rms=abs_rms
            abs_om_rms = float(np.sqrt(np.mean((res["omega_occ"] - truth_final["omega_occ"]) ** 2)))
            rows.append(dict(
                material=material, shell=shell, olppo=use_olppo, radius_A=round(radius_A, 4),
                model=arm_name, quantity="omega_occ_abs", window="occ_all512",
                rel_rms_pct=round(abs_om_rms, 6), rel_mae_pct=round(float(np.mean(np.abs(res["omega_occ"]))), 6),
                med_rel_pct=0.0, corr=0.0,
                band_all_meV=round(b_rms[0], 4),
                band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                ghost_k=ghost, ref_rms=round(abs_om_rms, 6), n_pts=len(k_final), n_excl=0,
            ))

        for q_name, pred, ref_arr, w_tag, n_ex in quants:
            st = error_stats(pred, ref_arr)
            rows.append(dict(
                material=material, shell=shell, olppo=use_olppo, radius_A=round(radius_A, 4),
                model=arm_name, quantity=q_name, window=w_tag,
                rel_rms_pct=round(st["rel_rms_pct"], 4),
                rel_mae_pct=round(st["rel_mae_pct"], 4),
                med_rel_pct=round(st["med_rel_pct"], 4),
                corr=round(st["corr"], 6),
                band_all_meV=round(b_rms[0], 4),
                band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                ghost_k=ghost,
                ref_rms=round(st["ref_rms"], 6),
                n_pts=st["n_pts"], n_excl=n_ex,
            ))

    meta_records.append(dict(
        material=material, shell=shell, olppo=use_olppo, p_source=p_source,
        selected=dict(
            C1_reg=sel_reg["tag"], J1=sel_j1["tag"], J2=sel_j2["tag"],
            c1o_dev_band_meV=round(c1o_dev_band, 4),
        ),
        seconds=round(time.monotonic() - t0, 2),
    ))
    print(f"[{material:8s} s{shell}] DONE in {time.monotonic()-t0:.1f}s ({len(rows)} rows, p_source={p_source})", flush=True)
    return rows, meta_records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--materials", nargs="+", default=ALL_MATS)
    p.add_argument("--shells", nargs="+", type=int, default=[1, 2])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--final-kpts", default="final_kpts.npy")
    p.add_argument("--out", default="e5b_final_table.csv")
    p.add_argument("--meta-out", default="e5b_final_meta.json")
    p.add_argument("--save-models", default="e5b_final_models")
    p.add_argument("--no-fill-missing-p", action="store_true")
    args = p.parse_args()

    if args.self_check:
        run_self_checks()
        return

    t0 = time.monotonic()
    tasks = [(m, s) for m in args.materials for s in args.shells]
    all_rows, all_meta = [], []
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(run_material_shell, m, s, args.final_kpts, args.save_models, not args.no_fill_missing_p)
                for m, s in tasks
            ]
            for f in futs:
                r, mt = f.result()
                all_rows.extend(r)
                all_meta.extend(mt)
    else:
        for m, s in tasks:
            r, mt = run_material_shell(m, s, args.final_kpts, args.save_models, not args.no_fill_missing_p)
            all_rows.extend(r)
            all_meta.extend(mt)

    out_path = Path(args.out)
    fieldnames = list(all_rows[0].keys())
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    Path(args.meta_out).write_text(json.dumps(all_meta, indent=2) + "\n")
    print(f"Wrote {len(all_rows)} rows to {out_path} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
