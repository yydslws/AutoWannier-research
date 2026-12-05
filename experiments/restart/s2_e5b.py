"""E5b: Short-range joint band + quantum-geometry fitting on dev8 x shell 1/2.

Compares four arms under the exact same atom-centered口径 and validation points as s2_probe.py:
  - C1+r   : existing E4a C1o/C1n + borrowed B0 truncated r_W(R) (already in s2_table.csv)
  - C1-reg : orthogonal H(R) fitted with L_band + mu * (1/nw) ||H - H_B0||_F^2, mu swept 3 values, r borrowed from B0
  - J1     : orthogonal H(R) fitted with L_band + lam * L_proj(H), lam swept 3 values, r borrowed from B0
  - J2     : orthogonal H(R) + off-diagonal r_x(R), r_y(R) jointly fitted with
             L_band + lam * [L_proj(H) + w_geom * (L_A + c_v * L_v + c_om * L_Ombar) + c_r * L_rreg]

All fitting and hyperparameter selection use ONLY dev_kpoints() (24x24 = 576 pts);
val_kpoints() (512 pts) is used strictly for final scoring and Pareto frontier plotting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from e4_direct import Hoppings, fourier
from r2_core import AO, Model, adj, capacity, dev_kpoints, matrices, rms, val_kpoints
from s2_probe import (
    DEV8,
    FD_DK,
    GAP_EXCL_EV,
    NON_CENTRO,
    build_b0_position_operators,
    error_stats,
    eval_ao_from_cache,
    eval_wann_rfull,
    fd_observables_from_stencil,
    get_tau_ao,
    make_ao_stencil_cache,
    symmetrize_r_op,
)
from scipy.linalg import eigvalsh


MU_SWEEP = (1e-4, 1e-3, 1e-2)
LAM_SWEEP = (1e-3, 1e-2, 1e-1)
GROUP_TOL_EV = 1e-2
PROJ_EPS = 1e-5

# Fixed physical scale-matching constants for J2 (not tuned per material)
J2_W_GEOM = 1e-2      # Å^-2: puts L_A (~100x L_proj) on the same scale as L_proj
J2_C_VEL = 0.1        # eV^-2: balances interband velocity L_v with interband Berry connection L_A
J2_C_OMBAR = 0.05     # Å^-2: pins Wannier-gauge curl Omega_bar on target subspace
J2_C_RREG = 1e-4      # Å^-2: gentle nullspace anchor on r(R) - r_B0_cut(R)


def group_bands(ek, n, tol=GROUP_TOL_EV):
    """Group all nw bands by gap < tol; return degenerate groups strictly inside 0..n-1."""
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


def build_dev_reference(ao, model, r_w_full, r2_w_full, dev, n, nw, vbm, cbm, band_rel, occ_rel):
    """Precompute untruncated B0 Wannier-basis reference data on dev_kpoints()."""
    r_w_sym = symmetrize_r_op(model.r, r_w_full)
    r2_w_sym = symmetrize_r_op(model.r, r2_w_full)
    R_full_cart = model.r @ ao.lat.T
    ph_full = np.exp(2j * np.pi * dev @ model.r.T)

    Hf = fourier(ph_full, model.h)
    Hf = 0.5 * (Hf + adj(Hf))
    Ef, Vf = np.linalg.eigh(Hf)
    target = Ef[:, :n]

    weights = np.where(np.abs(target - ao.ef) <= 2.0, 4.0, 1.0)
    weights /= weights.sum()

    nk = len(dev)
    W_same = np.zeros((nk, nw, nw), dtype=float)
    same_mask = np.zeros((nk, nw, nw), dtype=bool)
    proj_const = 0.0

    # Weight matrix in ref eigenbasis for L_A + c_v * L_v
    W_vel_A = np.zeros((nk, nw, nw), dtype=float)

    for k in range(nk):
        ek = Ef[k]
        groups = group_bands(ek, n, tol=GROUP_TOL_EV)
        for g in groups:
            w_g = float(weights[k, g].mean())
            proj_const += w_g * len(g)
            g_arr = np.asarray(g, dtype=int)
            W_same[k][np.ix_(g_arr, g_arr)] = w_g
            same_mask[k][np.ix_(g_arr, g_arr)] = True
            for mi in g:
                for li in range(nw):
                    if li in g:
                        continue
                    de = ek[mi] - ek[li]
                    val = J2_C_VEL
                    if abs(de) >= GAP_EXCL_EV:
                        val += 1.0 / (de * de)
                    W_vel_A[k, li, mi] = w_g * val

    diff_mask = ~same_mask

    # Reference velocity & Wannier curl on dev
    dHfx = np.einsum("kr,r,rij->kij", ph_full, 1j * R_full_cart[:, 0], model.h)
    dHfy = np.einsum("kr,r,rij->kij", ph_full, 1j * R_full_cart[:, 1], model.h)
    dHfx = 0.5 * (dHfx + adj(dHfx))
    dHfy = 0.5 * (dHfy + adj(dHfy))

    Afx = fourier(ph_full, r_w_sym[:, 0]); Afx = 0.5 * (Afx + adj(Afx))
    Afy = fourier(ph_full, r_w_sym[:, 1]); Afy = 0.5 * (Afy + adj(Afy))
    dAfx_y = np.einsum("kr,r,rij->kij", ph_full, 1j * R_full_cart[:, 1], r_w_sym[:, 0])
    dAfy_x = np.einsum("kr,r,rij->kij", ph_full, 1j * R_full_cart[:, 0], r_w_sym[:, 1])

    Vref_x = dHfx + 1j * (Hf @ Afx - Afx @ Hf)
    Vref_y = dHfy + 1j * (Hf @ Afy - Afy @ Hf)
    Vref_x = 0.5 * (Vref_x + adj(Vref_x))
    Vref_y = 0.5 * (Vref_y + adj(Vref_y))

    Om_bar_ref = dAfy_x - dAfx_y - 1j * (Afx @ Afy - Afy @ Afx)
    Om_bar_ref = 0.5 * (Om_bar_ref + adj(Om_bar_ref))

    V_targ = Vf[:, :, :n]
    P_targ_ref = V_targ @ adj(V_targ)
    P_targ_ref = 0.5 * (P_targ_ref + adj(P_targ_ref))

    # Dev-only reference observables from untruncated B0 (for dev-only hyperparameter selection)
    E_d, _, _, om_d, _, _, om_occ_d, v2_d = eval_wann_rfull(
        model.r, model.h, r_w_sym, r2_w_sym, dev, ao.lat, band_rel, occ_rel, vbm, cbm
    )
    # Dev band mask (same rules as val, strictly computed from dev Ef)
    win_ev = 2.0
    in_win_d = np.abs(target - ao.ef) <= win_ev
    if not in_win_d.any():
        win_ev = 3.5
        in_win_d = np.abs(target - ao.ef) <= win_ev

    def gap_in_b0(b_rel):
        g_lo = np.abs(Ef[:, b_rel] - Ef[:, b_rel - 1]) if b_rel > 0 else np.full(nk, 1e9)
        g_hi = np.abs(Ef[:, b_rel + 1] - Ef[:, b_rel]) if b_rel + 1 < nw else np.full(nk, 1e9)
        return np.minimum(g_lo, g_hi)

    dev_band_mask = np.zeros((nk, len(band_rel)), dtype=bool)
    for ib, b in enumerate(band_rel):
        dev_band_mask[:, ib] = in_win_d[:, b] & (gap_in_b0(b) >= GAP_EXCL_EV)
    dev_v2_mask = (gap_in_b0(vbm) >= GAP_EXCL_EV) & (gap_in_b0(cbm) >= GAP_EXCL_EV)

    return dict(
        target=target,
        weights=weights,
        Ef=Ef,
        Vf=Vf,
        Vfh=adj(Vf),
        W_same=W_same,
        diff_mask=diff_mask,
        proj_const=proj_const,
        W_vel_A=W_vel_A,
        Vref_x=Vref_x,
        Vref_y=Vref_y,
        Om_bar_ref=Om_bar_ref,
        P_targ_ref=P_targ_ref,
        dev_om_ref=om_d,
        dev_om_occ_ref=om_occ_d,
        dev_v2_ref=v2_d,
        dev_band_mask=dev_band_mask,
        dev_v2_mask=dev_v2_mask,
    )


def _proj_loss_and_grad(Ek, Vk, ref):
    """Vectorized gauge-invariant band-group projector loss and exact eigenbasis gradient G_k."""
    Vfh = ref["Vfh"]
    W_same = ref["W_same"]
    diff_mask = ref["diff_mask"]

    # O[k, r, m] = (Vf[k]^H @ Vk[k])[r, m]
    O = Vfh @ Vk
    loss = float(ref["proj_const"] - np.sum(W_same * (O.real ** 2 + O.imag ** 2)))

    # M[k, m, l] = sum_r W_same[k, r, m] * O[k, r, m]^* * O[k, r, l]
    S = W_same * O.conj()
    M = S.swapaxes(-1, -2) @ O

    dE = Ek[:, :, None] - Ek[:, None, :]
    inv_dE = np.where(diff_mask, dE / (dE * dE + PROJ_EPS * PROJ_EPS), 0.0)
    T = -M * inv_dE
    G_eig = T + adj(T)
    G_k = Vk @ G_eig @ adj(Vk)
    G_k = 0.5 * (G_k + adj(G_k))
    return loss, G_k


def fit_c1_reg(r_cut, h_b0, dev, ref, mu, maxiter=3000):
    """C1-reg: L_band(H) + mu * (1/nw) ||H - H_B0||_F^2."""
    nw = h_b0.shape[1]
    n = ref["target"].shape[1]
    weights = ref["weights"]
    target = ref["target"]
    basis = Hoppings(r_cut, nw)
    phase = np.exp(2j * np.pi * dev @ r_cut.T)
    phase_h = phase.conj().T
    x0 = basis.pack(h_b0)

    def objective(x):
        h_r = basis.unpack(x)
        Hk = fourier(phase, h_r)
        Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)
        diff = Ek[:, :n] - target
        l_band = float(np.sum(weights * (diff ** 2)))
        Vt = Vk[:, :, :n]
        Gk = (Vt * (2.0 * weights * diff)[:, None, :]) @ adj(Vt)
        B_h = fourier(phase_h, Gk)

        dh = h_r - h_b0
        l_reg = float(np.sum(dh.real ** 2 + dh.imag ** 2) / nw)
        B_h = B_h + (2.0 * mu / nw) * dh
        return l_band + mu * l_reg, basis.gradient(B_h)

    res = minimize(
        objective, x0, jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-13, gtol=1e-6),
    )
    h_opt = basis.unpack(res.x)
    return h_opt, res


def fit_j1(r_cut, h_b0, dev, ref, lam, maxiter=3000):
    """J1: L_band(H) + lam * L_proj(H)."""
    nw = h_b0.shape[1]
    n = ref["target"].shape[1]
    weights = ref["weights"]
    target = ref["target"]
    basis = Hoppings(r_cut, nw)
    phase = np.exp(2j * np.pi * dev @ r_cut.T)
    phase_h = phase.conj().T
    x0 = basis.pack(h_b0)

    def objective(x):
        h_r = basis.unpack(x)
        Hk = fourier(phase, h_r)
        Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)

        diff = Ek[:, :n] - target
        l_band = float(np.sum(weights * (diff ** 2)))
        Vt = Vk[:, :, :n]
        Gk = (Vt * (2.0 * weights * diff)[:, None, :]) @ adj(Vt)

        l_proj, G_proj = _proj_loss_and_grad(Ek, Vk, ref)
        Gk = Gk + lam * G_proj
        B_h = fourier(phase_h, Gk)
        return l_band + lam * l_proj, basis.gradient(B_h)

    res = minimize(
        objective, x0, jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-13, gtol=1e-6),
    )
    h_opt = basis.unpack(res.x)
    return h_opt, res


def make_j2_objective(r_cut, h_init, rw_cut, dev, lat, ref, lam):
    """Build (x0, objective, unpack_fn) for J2 joint (H, r_x, r_y) optimization."""
    nw = h_init.shape[1]
    n = ref["target"].shape[1]
    nk = len(dev)
    weights = ref["weights"]
    target = ref["target"]
    Vf = ref["Vf"]
    Vfh = ref["Vfh"]
    W_vel_A = ref["W_vel_A"]
    Vref_x = ref["Vref_x"]
    Vref_y = ref["Vref_y"]
    Om_bar_ref = ref["Om_bar_ref"]
    P_targ_ref = ref["P_targ_ref"]

    basis = Hoppings(r_cut, nw)
    phase = np.exp(2j * np.pi * dev @ r_cut.T)
    phase_h = phase.conj().T
    R_cart = r_cut @ lat.T
    iRx = 1j * R_cart[:, 0]
    iRy = 1j * R_cart[:, 1]
    # Precompute derivative Fourier kernels for speed: (nk, nr)
    ph_dx = phase * iRx[None, :]
    ph_dy = phase * iRy[None, :]

    rx0 = rw_cut[:, 0].copy()
    ry0 = rw_cut[:, 1].copy()
    xh0 = basis.pack(h_init)
    xrx0 = basis.pack(rx0)
    xry0 = basis.pack(ry0)
    nb = len(xh0)
    x0 = np.concatenate([xh0, xrx0, xry0])

    w_v = lam * J2_W_GEOM
    w_om = lam * J2_W_GEOM * J2_C_OMBAR
    w_rr = lam * J2_C_RREG

    def unpack_all(x):
        h_r = basis.unpack(x[:nb])
        rx_r = basis.unpack(x[nb:2 * nb])
        ry_r = basis.unpack(x[2 * nb:])
        return h_r, rx_r, ry_r

    def objective(x):
        h_r, rx_r, ry_r = unpack_all(x)
        Hk = fourier(phase, h_r); Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)

        # 1. Band loss
        diff = Ek[:, :n] - target
        l_band = float(np.sum(weights * (diff ** 2)))
        Vt = Vk[:, :, :n]
        Gk_h = (Vt * (2.0 * weights * diff)[:, None, :]) @ adj(Vt)

        # 2. Projector loss
        l_proj, G_proj = _proj_loss_and_grad(Ek, Vk, ref)
        Gk_h = Gk_h + lam * G_proj

        # 3. Interband velocity + Berry connection loss
        dHx = fourier(ph_dx, h_r); dHx = 0.5 * (dHx + adj(dHx))
        dHy = fourier(ph_dy, h_r); dHy = 0.5 * (dHy + adj(dHy))
        Ax = fourier(phase, rx_r); Ax = 0.5 * (Ax + adj(Ax))
        Ay = fourier(phase, ry_r); Ay = 0.5 * (Ay + adj(Ay))

        Vx = dHx + 1j * (Hk @ Ax - Ax @ Hk)
        Vy = dHy + 1j * (Hk @ Ay - Ay @ Hk)
        dVx = Vx - Vref_x
        dVy = Vy - Vref_y
        dVx_b = Vfh @ dVx @ Vf
        dVy_b = Vfh @ dVy @ Vf

        l_va = float(np.sum(W_vel_A * (dVx_b.real ** 2 + dVx_b.imag ** 2
                                       + dVy_b.real ** 2 + dVy_b.imag ** 2)))

        Dx_w = Vf @ ((2.0 * w_v * W_vel_A) * dVx_b) @ Vfh
        Dy_w = Vf @ ((2.0 * w_v * W_vel_A) * dVy_b) @ Vfh
        GVx = 0.5 * (Dx_w + adj(Dx_w))
        GVy = 0.5 * (Dy_w + adj(Dy_w))

        # Gradients from Vx, Vy -> H, dHx, dHy, Ax, Ay
        Gk_h = Gk_h + 1j * (Ax @ GVx - GVx @ Ax) + 1j * (Ay @ GVy - GVy @ Ay)
        B_h = fourier(phase_h, Gk_h)
        B_h = B_h + (-iRx)[:, None, None] * fourier(phase_h, GVx)
        B_h = B_h + (-iRy)[:, None, None] * fourier(phase_h, GVy)

        Gk_ax = 1j * (GVx @ Hk - Hk @ GVx)
        Gk_ay = 1j * (GVy @ Hk - Hk @ GVy)

        # 4. Wannier-gauge curl Omega_bar loss on target subspace
        dAx_y = fourier(ph_dy, rx_r)
        dAy_x = fourier(ph_dx, ry_r)
        Om_bar = dAy_x - dAx_y - 1j * (Ax @ Ay - Ay @ Ax)
        Om_bar = 0.5 * (Om_bar + adj(Om_bar))
        dOm = Om_bar - Om_bar_ref
        P_dOm_P = P_targ_ref @ dOm @ P_targ_ref
        l_om = float(np.sum(P_dOm_P.real ** 2 + P_dOm_P.imag ** 2) / (nk * n))

        G_om = (2.0 * w_om / (nk * n)) * P_dOm_P
        G_om = 0.5 * (G_om + adj(G_om))

        Gk_ax = Gk_ax - 1j * (Ay @ G_om - G_om @ Ay)
        Gk_ay = Gk_ay + 1j * (Ax @ G_om - G_om @ Ax)

        B_rx = fourier(phase_h, Gk_ax) + (+iRy)[:, None, None] * fourier(phase_h, G_om)
        B_ry = fourier(phase_h, Gk_ay) + (-iRx)[:, None, None] * fourier(phase_h, G_om)

        # 5. Gentle r(R) anchor to truncated B0 r_W(R)
        drx = rx_r - rx0
        dry = ry_r - ry0
        l_rr = float(np.sum(drx.real ** 2 + drx.imag ** 2 + dry.real ** 2 + dry.imag ** 2) / nw)
        B_rx = B_rx + (2.0 * w_rr / nw) * drx
        B_ry = B_ry + (2.0 * w_rr / nw) * dry

        total = l_band + lam * l_proj + w_v * l_va + w_om * l_om + w_rr * l_rr
        grad = np.concatenate([basis.gradient(B_h), basis.gradient(B_rx), basis.gradient(B_ry)])
        return total, grad

    return x0, objective, unpack_all


def fit_j2(r_cut, h_init, rw_cut, dev, lat, ref, lam, maxiter=1500):
    """J2: joint (H, r_x, r_y) fit warm-started from J1(lam) H and truncated B0 r_W."""
    x0, objective, unpack_all = make_j2_objective(r_cut, h_init, rw_cut, dev, lat, ref, lam)
    res = minimize(
        objective, x0, jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxfun=100000, ftol=1e-13, gtol=1e-6),
    )
    h_opt, rx_opt, ry_opt = unpack_all(res.x)
    rw_opt = rw_cut.copy()
    rw_opt[:, 0] = rx_opt
    rw_opt[:, 1] = ry_opt
    return h_opt, rw_opt, res


def dev_geom_score(material, r_cut, h_r, rw_r, r2w_cut, dev, lat, ref, band_rel, occ_rel, vbm, cbm, ef):
    """Strictly dev-only band RMS + geometry score against untruncated B0 for hyperparameter selection."""
    E_d, _, _, om_d, _, _, om_occ_d, v2_d = eval_wann_rfull(
        r_cut, h_r, rw_r, r2w_cut, dev, lat, band_rel, occ_rel, vbm, cbm
    )
    n = ref["target"].shape[1]
    b_rms = rms(E_d[:, :n] - ref["target"], ref["target"], ef)
    v2_err = error_stats(v2_d[ref["dev_v2_mask"]], ref["dev_v2_ref"][ref["dev_v2_mask"]])["rel_rms_pct"]
    if material in NON_CENTRO:
        om_err = error_stats(om_d[ref["dev_band_mask"]], ref["dev_om_ref"][ref["dev_band_mask"]])["rel_rms_pct"]
        om_occ_err = error_stats(om_occ_d, ref["dev_om_occ_ref"])["rel_rms_pct"]
        geom_score = (om_err + v2_err + om_occ_err) / 3.0
    else:
        om_err = float("nan")
        om_occ_err = float("nan")
        geom_score = v2_err
    return dict(
        dev_band_all_meV=b_rms[0],
        dev_band_Ef2_meV=b_rms[1],
        dev_om_pct=om_err,
        dev_om_occ_pct=om_occ_err,
        dev_v2_pct=v2_err,
        dev_geom_score=geom_score,
    )


def pick_dev_selected(candidates, c1o_dev_band_meV):
    """Strictly dev-only selection among 3 sweep points: band RMS <= max(1.5 meV, 2*C1o_dev), min dev_geom_score."""
    cap = max(1.5, 2.0 * c1o_dev_band_meV)
    feasible = [c for c in candidates if c["dev_stats"]["dev_band_all_meV"] <= cap]
    pool = feasible if feasible else [min(candidates, key=lambda c: c["dev_stats"]["dev_band_all_meV"])]
    return min(pool, key=lambda c: c["dev_stats"]["dev_geom_score"])


def run_grad_check(material="MoS2", shell=1):
    """Finite-difference verification of C1-reg, J1, and J2 analytical gradients."""
    root = Path(os.environ["AW_DATA"])
    old = root / "restart-e3"
    src = root / "l7-dual-36mat-20261201/runs" / material
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    tau_ao = get_tau_ao(ao)
    n, offset, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model = Model(base, mesh=mesh)
    tau_w, r_w_full, r2_w_full = build_b0_position_operators(ao, tau_ao, base, mesh)

    # Use a 64-point subset of dev for fast exact FD check
    dev_sub = dev_kpoints()[::9]
    e3_rows = list(csv.DictReader((old / "dev8_summary.csv").open()))
    row_e3 = next(v for v in e3_rows if v["material"] == material and int(v["shell"]) == shell)
    folder_d1 = next((old / "fits").glob(
        f"{material}-r2-{nw - n}-{shell}-4-{row_e3['picked_seed']}-mu{float(row_e3['picked_mu']):g}-sc1-K1000-active"
    ))
    radius_A = float(json.loads((folder_d1 / "result.json").read_text())["radius_A"])
    keep = np.linalg.norm(model.r @ ao.lat.T, axis=1) <= radius_A + 1e-8
    r_cut, h_b0 = model.r[keep], model.h[keep]
    rw_cut = symmetrize_r_op(r_cut, r_w_full[keep])
    r2w_cut = symmetrize_r_op(r_cut, r2_w_full[keep])

    # Identify bands
    H_ao_d, S_ao_d = matrices(ao, dev_sub)
    ev = np.array([eigvalsh(h, s, subset_by_index=(offset, offset + n - 1)) for h, s in zip(H_ao_d, S_ao_d)])
    below_ef = np.where(ev.max(axis=0) <= ao.ef + 0.05)[0]
    vbm = int(below_ef[-1]); cbm = vbm + 1
    occ_rel = list(range(0, vbm + 1))
    band_rel = np.where((np.abs(ev - ao.ef) <= 2.0).any(axis=0))[0].tolist()

    ref = build_dev_reference(ao, model, r_w_full, r2_w_full, dev_sub, n, nw, vbm, cbm, band_rel, occ_rel)
    rng = np.random.default_rng(42)

    def check_fn(name, x0, fn, eps=1e-6, n_dirs=12):
        x = x0 + rng.normal(0, 1e-3, len(x0))
        f0, g0 = fn(x)
        max_rel = 0.0
        for _ in range(n_dirs):
            d = rng.normal(0, 1.0, len(x0))
            d /= np.linalg.norm(d)
            fp, _ = fn(x + eps * d)
            fm, _ = fn(x - eps * d)
            fd = (fp - fm) / (2 * eps)
            an = float(np.dot(g0, d))
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-12)
            max_rel = max(max_rel, rel)
        print(f"[GRAD CHECK] {name:10s}: f0={f0:.4e}, |g|={np.linalg.norm(g0):.4e}, max_rel_err={max_rel:.3e}")
        assert max_rel < 1e-5, f"Gradient check failed for {name}: {max_rel}"

    # 1. C1-reg
    basis = Hoppings(r_cut, nw)
    phase = np.exp(2j * np.pi * dev_sub @ r_cut.T)
    phase_h = phase.conj().T
    x_h = basis.pack(h_b0)
    def obj_reg(x):
        h_r = basis.unpack(x)
        Hk = fourier(phase, h_r); Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)
        diff = Ek[:, :n] - ref["target"]
        l_b = float(np.sum(ref["weights"] * diff ** 2))
        Vt = Vk[:, :, :n]
        B_h = fourier(phase_h, (Vt * (2 * ref["weights"] * diff)[:, None, :]) @ adj(Vt))
        dh = h_r - h_b0
        l_r = float(np.sum(dh.real ** 2 + dh.imag ** 2) / nw)
        return l_b + 1e-3 * l_r, basis.gradient(B_h + (2e-3 / nw) * dh)
    check_fn("C1-reg", x_h, obj_reg)

    # 2. J1
    def obj_j1(x):
        h_r = basis.unpack(x)
        Hk = fourier(phase, h_r); Hk = 0.5 * (Hk + adj(Hk))
        Ek, Vk = np.linalg.eigh(Hk)
        diff = Ek[:, :n] - ref["target"]
        l_b = float(np.sum(ref["weights"] * diff ** 2))
        Vt = Vk[:, :, :n]
        Gk = (Vt * (2 * ref["weights"] * diff)[:, None, :]) @ adj(Vt)
        lp, gp = _proj_loss_and_grad(Ek, Vk, ref)
        return l_b + 1e-2 * lp, basis.gradient(fourier(phase_h, Gk + 1e-2 * gp))
    check_fn("J1", x_h, obj_j1)

    # 3. J2 (full H, rx, ry)
    x_j2, obj_j2, _ = make_j2_objective(r_cut, h_b0, rw_cut, dev_sub, ao.lat, ref, lam=1e-2)
    check_fn("J2-all", x_j2, obj_j2)
    # Also check r-only slice and H-only slice explicitly
    nb = len(x_h)
    def check_slice(label, lo, hi):
        x = x_j2 + rng.normal(0, 1e-3, len(x_j2))
        f0, g0 = obj_j2(x)
        max_rel = 0.0
        for _ in range(8):
            d = np.zeros_like(x)
            dv = rng.normal(0, 1.0, hi - lo); dv /= np.linalg.norm(dv)
            d[lo:hi] = dv
            fp, _ = obj_j2(x + 1e-6 * d)
            fm, _ = obj_j2(x - 1e-6 * d)
            fd = (fp - fm) / 2e-6
            an = float(np.dot(g0, d))
            max_rel = max(max_rel, abs(fd - an) / max(abs(fd), abs(an), 1e-12))
        print(f"[GRAD CHECK] {label:10s}: max_rel_err={max_rel:.3e}")
        assert max_rel < 1e-5, f"Slice grad check failed for {label}: {max_rel}"
    check_slice("J2-H", 0, nb)
    check_slice("J2-rx", nb, 2 * nb)
    check_slice("J2-ry", 2 * nb, 3 * nb)
    print("ALL GRADIENT CHECKS PASSED!")


def run_material(material, shells=(1, 2), save_dir=None):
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
    dev = dev_kpoints()
    val = val_kpoints()

    # Exact AO reference bands on val_kpoints (identical to s2_probe.py)
    H_ao_v, S_ao_v = matrices(ao, val)
    evals_ao_full = np.array([eigvalsh(h, s) for h, s in zip(H_ao_v, S_ao_v)])
    target_val = evals_ao_full[:, offset:offset + n]

    below_ef = np.where(target_val.max(axis=0) <= ao.ef + 0.05)[0]
    vbm = int(below_ef[-1])
    cbm = vbm + 1
    occ_rel = list(range(0, vbm + 1))

    win_ev = 2.0
    in_win = np.abs(target_val - ao.ef) <= win_ev
    if not in_win.any():
        win_ev = 3.5
        in_win = np.abs(target_val - ao.ef) <= win_ev
    win_label = f"Ef+-{win_ev:g}eV"
    band_rel = np.where(in_win.any(axis=0))[0].tolist()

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

    # AO reference observables on val (identical to s2_probe.py)
    ao_cache = make_ao_stencil_cache(ao, val, ao.B, dk=FD_DK)
    ao_bands = [offset + b for b in band_rel]
    ao_occ = [offset + b for b in occ_rel]
    ao_stencil = [eval_ao_from_cache(entry, tau_ao, ao.B) for entry in ao_cache]
    _, g_ao, om_ao, g_occ_ao, om_occ_ao, v2_ao = fd_observables_from_stencil(
        ao_stencil, ao_bands, ao_occ, offset + vbm, offset + cbm
    )

    # Build B0 position operators and dev reference
    _, r_w_full, r2_w_full = build_b0_position_operators(ao, tau_ao, base, mesh)
    ref = build_dev_reference(ao, model, r_w_full, r2_w_full, dev, n, nw, vbm, cbm, band_rel, occ_rel)

    e3_rows = list(csv.DictReader((old / "dev8_summary.csv").open()))
    rows = []
    meta_records = []

    for shell in shells:
        row_e3 = next(v for v in e3_rows if v["material"] == material and int(v["shell"]) == shell)
        folder_d1 = next((old / "fits").glob(
            f"{material}-r2-{nw - n}-{shell}-4-{row_e3['picked_seed']}-mu{float(row_e3['picked_mu']):g}-sc1-K1000-active"
        ))
        radius_A = float(json.loads((folder_d1 / "result.json").read_text())["radius_A"])
        keep = np.linalg.norm(model.r @ ao.lat.T, axis=1) <= radius_A + 1e-8
        r_cut = model.r[keep]
        h_b0 = model.h[keep]
        rw_cut = symmetrize_r_op(r_cut, r_w_full[keep])
        r2w_cut = symmetrize_r_op(r_cut, r2_w_full[keep])

        comp_o = json.loads((e4 / "fits" / material / str(shell) / "C1o" / "comparison.json").read_text())
        c1o_dev_band = float(comp_o["selected"]["rms"][0])

        arm_models = {}   # name -> (h_r, rw_r, fit_meta)

        # --- Arm 1: C1-reg sweep ---
        c1reg_cands = []
        for mu in MU_SWEEP:
            tf = time.monotonic()
            h_reg, res = fit_c1_reg(r_cut, h_b0, dev, ref, mu)
            dt = time.monotonic() - tf
            dstat = dev_geom_score(material, r_cut, h_reg, rw_cut, r2w_cut, dev, ao.lat, ref, band_rel, occ_rel, vbm, cbm, ao.ef)
            tag = f"C1-reg-mu{mu:g}"
            fmeta = dict(material=material, shell=shell, arm="C1-reg", tag=tag, hp=mu,
                         steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2),
                         dev_stats=dstat)
            c1reg_cands.append(dict(tag=tag, h_r=h_reg, rw_r=rw_cut, dev_stats=dstat, meta=fmeta))
            arm_models[tag] = (h_reg, rw_cut, fmeta)
            meta_records.append(fmeta)
            print(f"  [{material:8s} s{shell}] {tag:16s} nit={res.nit:4d} {dt:5.1f}s | dev band={dstat['dev_band_all_meV']:.3f} meV, Om={dstat['dev_om_pct']:.2f}%, v2={dstat['dev_v2_pct']:.2f}%", flush=True)

        sel_reg = pick_dev_selected(c1reg_cands, c1o_dev_band)
        arm_models["C1-reg-sel"] = (sel_reg["h_r"], sel_reg["rw_r"], {**sel_reg["meta"], "selected_from": sel_reg["tag"]})

        # --- Arm 2: J1 sweep ---
        j1_cands = []
        j1_h_by_lam = {}
        for lam in LAM_SWEEP:
            tf = time.monotonic()
            h_j1, res = fit_j1(r_cut, h_b0, dev, ref, lam)
            dt = time.monotonic() - tf
            dstat = dev_geom_score(material, r_cut, h_j1, rw_cut, r2w_cut, dev, ao.lat, ref, band_rel, occ_rel, vbm, cbm, ao.ef)
            tag = f"J1-lam{lam:g}"
            fmeta = dict(material=material, shell=shell, arm="J1", tag=tag, hp=lam,
                         steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2),
                         dev_stats=dstat)
            j1_cands.append(dict(tag=tag, h_r=h_j1, rw_r=rw_cut, dev_stats=dstat, meta=fmeta))
            j1_h_by_lam[lam] = h_j1
            arm_models[tag] = (h_j1, rw_cut, fmeta)
            meta_records.append(fmeta)
            print(f"  [{material:8s} s{shell}] {tag:16s} nit={res.nit:4d} {dt:5.1f}s | dev band={dstat['dev_band_all_meV']:.3f} meV, Om={dstat['dev_om_pct']:.2f}%, v2={dstat['dev_v2_pct']:.2f}%", flush=True)

        sel_j1 = pick_dev_selected(j1_cands, c1o_dev_band)
        arm_models["J1-sel"] = (sel_j1["h_r"], sel_j1["rw_r"], {**sel_j1["meta"], "selected_from": sel_j1["tag"]})

        # --- Arm 3: J2 sweep (warm-started from J1(lam) H and truncated B0 r_W) ---
        j2_cands = []
        for lam in LAM_SWEEP:
            tf = time.monotonic()
            h_j2, rw_j2, res = fit_j2(r_cut, j1_h_by_lam[lam], rw_cut, dev, ao.lat, ref, lam)
            dt = time.monotonic() - tf
            dstat = dev_geom_score(material, r_cut, h_j2, rw_j2, r2w_cut, dev, ao.lat, ref, band_rel, occ_rel, vbm, cbm, ao.ef)
            tag = f"J2-lam{lam:g}"
            fmeta = dict(material=material, shell=shell, arm="J2", tag=tag, hp=lam,
                         steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2),
                         dev_stats=dstat)
            j2_cands.append(dict(tag=tag, h_r=h_j2, rw_r=rw_j2, dev_stats=dstat, meta=fmeta))
            arm_models[tag] = (h_j2, rw_j2, fmeta)
            meta_records.append(fmeta)
            print(f"  [{material:8s} s{shell}] {tag:16s} nit={res.nit:4d} {dt:5.1f}s | dev band={dstat['dev_band_all_meV']:.3f} meV, Om={dstat['dev_om_pct']:.2f}%, v2={dstat['dev_v2_pct']:.2f}%", flush=True)

        sel_j2 = pick_dev_selected(j2_cands, c1o_dev_band)
        arm_models["J2-sel"] = (sel_j2["h_r"], sel_j2["rw_r"], {**sel_j2["meta"], "selected_from": sel_j2["tag"]})

        # Save fitted models if requested
        if save_dir is not None:
            mdir = Path(save_dir) / material / str(shell)
            mdir.mkdir(parents=True, exist_ok=True)
            for tag in ("C1-reg-sel", "J1-sel", "J2-sel"):
                h_s, rw_s, _ = arm_models[tag]
                np.savez(mdir / f"{tag}.npz", r=r_cut, h=h_s, rw=rw_s)

        # Evaluate ALL models strictly ONCE on independent val_kpoints()
        for arm_name, (h_r, rw_r, _) in arm_models.items():
            E_m, g_in, g_tot, om_m, g_o_in, g_o_tot, om_o_m, v2_m = eval_wann_rfull(
                r_cut, h_r, rw_r, r2w_cut, val, ao.lat, band_rel, occ_rel, vbm, cbm
            )
            b_rms = rms(E_m[:, :n] - target_val, target_val, ao.ef)
            # Emit base arm + "+r2" arm (same convention as s2_probe.py)
            for suffix, g_use, go_use in (("", g_in, g_o_in), ("+r2", g_tot, g_o_tot)):
                m_label = arm_name + suffix
                quants = [
                    ("tr_g", g_use[band_mask], g_ao[band_mask], win_label, n_excl_band),
                    ("tr_g_occ", go_use, g_occ_ao, "occ_all512", 0),
                    ("v2_cv", v2_m[v2_mask], v2_ao[v2_mask], "vbm_cbm", n_excl_v2),
                ]
                if material in NON_CENTRO:
                    quants.insert(1, ("omega", om_m[band_mask], om_ao[band_mask], win_label, n_excl_band))
                    quants.insert(3, ("omega_occ", om_o_m, om_occ_ao, "occ_all512", 0))
                for q_name, pred, ref_arr, w_tag, n_ex in quants:
                    if suffix == "+r2" and q_name not in ("tr_g", "tr_g_occ"):
                        continue
                    st = error_stats(pred, ref_arr)
                    rows.append(dict(
                        material=material,
                        shell=shell,
                        radius_A=round(radius_A, 4),
                        model=m_label,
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

        meta_records.append(dict(
            material=material, shell=shell,
            selected=dict(
                C1_reg=sel_reg["tag"],
                J1=sel_j1["tag"],
                J2=sel_j2["tag"],
                c1o_dev_band_meV=round(c1o_dev_band, 4),
            ),
        ))

    print(f"[{material:8s}] finished in {time.monotonic() - t0:.1f}s ({len(rows)} rows)", flush=True)
    return rows, meta_records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grad-check", action="store_true")
    p.add_argument("--materials", nargs="+", default=DEV8)
    p.add_argument("--shells", nargs="+", type=int, default=[1, 2])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="e5b_rows.csv")
    p.add_argument("--append-to", default=None, help="Existing s2_table.csv to update cleanly (replaces prior E5b rows)")
    p.add_argument("--meta-out", default="e5b_meta.json")
    p.add_argument("--save-models", default="e5b_models")
    args = p.parse_args()

    if args.grad_check:
        run_grad_check("MoS2", 1)
        run_grad_check("GaN", 1)
        return

    t0 = time.monotonic()
    all_rows, all_meta = [], []
    tasks = [(m, (s,)) for m in args.materials for s in args.shells]
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_material, m, sh, args.save_models) for m, sh in tasks]
            for f in futs:
                r, mt = f.result()
                all_rows.extend(r)
                all_meta.extend(mt)
    else:
        for m, sh in tasks:
            r, mt = run_material(m, sh, args.save_models)
            all_rows.extend(r)
            all_meta.extend(mt)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_rows[0].keys())
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    Path(args.meta_out).write_text(json.dumps(all_meta, indent=2) + "\n")
    print(f"Wrote {len(all_rows)} E5b rows to {out_path} in {time.monotonic() - t0:.1f}s")

    if args.append_to:
        tgt = Path(args.append_to)
        existing = list(csv.DictReader(tgt.open()))
        # Keep only non-E5b rows (idempotent re-runs)
        e5b_prefixes = ("C1-reg-", "J1-", "J2-")
        base_rows = [r for r in existing if not r["model"].startswith(e5b_prefixes)]
        combined = base_rows + all_rows
        with tgt.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(combined)
        print(f"Updated {tgt}: {len(base_rows)} base rows + {len(all_rows)} E5b rows = {len(combined)} total rows")


if __name__ == "__main__":
    main()
