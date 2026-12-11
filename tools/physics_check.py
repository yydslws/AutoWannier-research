#!/usr/bin/env python3
"""Downstream condensed-matter physics checker for AutoWannier deliverables.

Reads ONLY standard Wannier90/AutoWannier output files (wannier90_hr.dat,
wannier90_tb.dat, report.json) and computes material-appropriate physical
observables (band gap, effective masses, DOS, Drude plasma frequency,
ferromagnetic moment, 2D valley Berry curvature & Chern number, SOC Kramers
splitting & 2D Z2 invariant, moire flat-band width & VHS, and H(R) decay).

Usage:
  autowannier check <out_dir> [--spin-down <dn_dir>] [--kgrid N] [--out <json>]
"""
import argparse
import json
import math
import os
import sys
import numpy as np

HBAR2_OVER_M0 = 7.619964231073853   # eV * Angstrom^2
E2_OVER_EPS0 = 180.95128169876497   # eV * Angstrom (= 4*pi*e^2/(4*pi*eps0))


def read_hr(hr_path):
    with open(hr_path) as f:
        lines = f.read().splitlines()
    nw = int(lines[1].strip())
    nr = int(lines[2].strip())
    deg = []
    idx = 3
    while len(deg) < nr:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg = np.array(deg[:nr], dtype=float)
    R = np.zeros((nr, 3), dtype=int)
    H = np.zeros((nr, nw, nw), dtype=np.complex128)
    for ir in range(nr):
        for _ in range(nw * nw):
            p = lines[idx].split(); idx += 1
            R[ir, 0] = int(p[0]); R[ir, 1] = int(p[1]); R[ir, 2] = int(p[2])
            H[ir, int(p[3]) - 1, int(p[4]) - 1] = float(p[5]) + 1j * float(p[6])
    return nw, R, deg, H


def read_tb(tb_path):
    with open(tb_path) as f:
        lines = f.read().splitlines()
    A = np.array([[float(x) for x in lines[i].split()] for i in (1, 2, 3)], dtype=float)
    nw = int(lines[4].strip())
    nr = int(lines[5].strip())
    deg = []
    idx = 6
    while len(deg) < nr:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg = np.array(deg[:nr], dtype=float)
    R = np.zeros((nr, 3), dtype=int)
    H = np.zeros((nr, nw, nw), dtype=np.complex128)
    for ir in range(nr):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        R[ir] = [int(x) for x in lines[idx].split()]; idx += 1
        for _ in range(nw * nw):
            p = lines[idx].split(); idx += 1
            H[ir, int(p[0]) - 1, int(p[1]) - 1] = float(p[2]) + 1j * float(p[3])
    pos = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
    for ir in range(nr):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines):
            break
        idx += 1  # skip R header
        for _ in range(nw * nw):
            p = lines[idx].split(); idx += 1
            m, n = int(p[0]) - 1, int(p[1]) - 1
            pos[ir, 0, m, n] = float(p[2]) + 1j * float(p[3])
            pos[ir, 1, m, n] = float(p[4]) + 1j * float(p[5])
            pos[ir, 2, m, n] = float(p[6]) + 1j * float(p[7])
    B = 2.0 * np.pi * np.linalg.inv(A).T
    vol = float(abs(np.linalg.det(A)))
    return A, B, vol, nw, R, deg, H, pos


def eval_H_batch(k_fracs, R, deg, H, chunk=2048):
    nk = len(k_fracs)
    nw = H.shape[1]
    out = np.empty((nk, nw), dtype=float)
    for s in range(0, nk, chunk):
        kf = k_fracs[s:s + chunk]
        phases = np.exp(2j * np.pi * (kf @ R.T)) / deg[None, :]
        Hk = np.tensordot(phases, H, axes=([1], [0]))
        Hk = 0.5 * (Hk + np.swapaxes(Hk.conj(), -1, -2))
        out[s:s + chunk] = np.linalg.eigvalsh(Hk)
    return out


def eval_E_vel_batch(k_fracs, R, deg, H, A, chunk=1024):
    nk = len(k_fracs)
    nw = H.shape[1]
    E_out = np.empty((nk, nw), dtype=float)
    vel_out = np.empty((nk, nw, 3), dtype=float)
    R_cart = R @ A
    for s in range(0, nk, chunk):
        kf = k_fracs[s:s + chunk]
        phases = np.exp(2j * np.pi * (kf @ R.T)) / deg[None, :]
        Hk = np.tensordot(phases, H, axes=([1], [0]))
        Hk = 0.5 * (Hk + np.swapaxes(Hk.conj(), -1, -2))
        E, V = np.linalg.eigh(Hk)
        E_out[s:s + chunk] = E
        for alpha in range(3):
            p_a = phases * (1j * R_cart[:, alpha])[None, :]
            dHa = np.tensordot(p_a, H, axes=([1], [0]))
            dHa = 0.5 * (dHa + np.swapaxes(dHa.conj(), -1, -2))
            tmp = np.einsum("kij,kjn->kin", dHa, V)
            vel_out[s:s + chunk, :, alpha] = np.real(np.einsum("kin,kin->kn", V.conj(), tmp))
    return E_out, vel_out


def audit_hr_decay(R, H, A):
    R_cart = R @ A
    r_norms = np.linalg.norm(R_cart, axis=1)
    h_norms = np.max(np.abs(H), axis=(1, 2))
    idx0 = np.where((R[:, 0] == 0) & (R[:, 1] == 0) & (R[:, 2] == 0))[0]
    h0 = float(h_norms[idx0[0]]) if len(idx0) else float(np.max(h_norms))
    max_r = float(np.max(r_norms)) if len(r_norms) else 0.0
    edge = h_norms[(r_norms >= 0.75 * max_r) & (r_norms > 1e-6)]
    h_edge = float(np.max(edge)) if len(edge) else 0.0
    return {
        "num_R": int(len(R)),
        "max_R_angstrom": round(max_r, 3),
        "max_H0_eV": round(h0, 5),
        "max_H_edge_eV": round(h_edge, 6),
        "edge_to_origin_ratio": round(h_edge / max(h0, 1e-12), 6),
    }


def effective_mass_at(k0_frac, band_idx, R, deg, H, A, B, dk_cart=0.01, dims=(0, 1, 2)):
    B_inv = np.linalg.inv(B)
    def energy_at(dk_c):
        kf = k0_frac + dk_c @ B_inv
        return float(eval_H_batch(kf[None, :], R, deg, H)[0, band_idx])
    e0 = energy_at(np.zeros(3))
    nd = len(dims)
    hess = np.zeros((nd, nd), dtype=float)
    for i, a in enumerate(dims):
        da = np.zeros(3); da[a] = dk_cart
        hess[i, i] = (energy_at(da) - 2.0 * e0 + energy_at(-da)) / (dk_cart ** 2)
        for j in range(i + 1, nd):
            b = dims[j]
            db = np.zeros(3); db[b] = dk_cart
            hij = (energy_at(da + db) - energy_at(da - db) - energy_at(-da + db) + energy_at(-da - db)) / (4.0 * dk_cart ** 2)
            hess[i, j] = hess[j, i] = hij
    curv = np.linalg.eigvalsh(hess)
    return sorted([round(float(abs(HBAR2_OVER_M0 / c)), 4) if abs(c) > 1e-6 else None for c in curv],
                  key=lambda x: float("inf") if x is None else x)


def kubo_berry_z(k_frac, n_occ, A, R, deg, H, pos=None):
    ph = np.exp(2j * np.pi * (R @ k_frac)) / deg
    R_cart = R @ A
    Hk = np.tensordot(ph, H, axes=(0, 0))
    Hk = 0.5 * (Hk + Hk.conj().T)
    E, U = np.linalg.eigh(Hk)
    dH_H = []
    for a in range(2):
        dHa = np.tensordot(ph * (1j * R_cart[:, a]), H, axes=(0, 0))
        dHa = 0.5 * (dHa + dHa.conj().T)
        dH_H.append(U.conj().T @ dHa @ U)
    D = [np.zeros_like(Hk) for _ in range(2)]
    for a in range(2):
        for n in range(n_occ):
            for m in range(n_occ, len(E)):
                de = E[n] - E[m]
                if abs(de) > 1e-7:
                    D[a][m, n] = dH_H[a][m, n] / de
                    D[a][n, m] = -np.conj(D[a][m, n])
    om_dd = float(-2.0 * np.imag(np.sum(D[0][:n_occ, n_occ:] * D[1][n_occ:, :n_occ].T)))
    if pos is None:
        return om_dd, om_dd
    AW = [0.5 * (np.tensordot(ph, pos[:, a], axes=(0, 0)) + np.tensordot(ph, pos[:, a], axes=(0, 0)).conj().T) for a in range(2)]
    dxy = np.tensordot(ph * (1j * R_cart[:, 0]), pos[:, 1], axes=(0, 0))
    dyx = np.tensordot(ph * (1j * R_cart[:, 1]), pos[:, 0], axes=(0, 0))
    OmW = 0.5 * ((dxy - dyx) + (dxy - dyx).conj().T)
    Abar = [U.conj().T @ AW[a] @ U for a in range(2)]
    Ombar = U.conj().T @ OmW @ U
    om_bar = float(np.real(np.trace(Ombar[:n_occ, :n_occ])))
    om_da = float(-2.0 * np.real(np.sum(Abar[0][:n_occ, n_occ:] * D[1][n_occ:, :n_occ].T + D[0][:n_occ, n_occ:] * Abar[1][n_occ:, :n_occ].T)))
    return float(om_bar + om_da + om_dd), om_dd


def fhs_chern_2d(nk, n_occ, R, deg, H):
    u_grid = np.empty((nk, nk, H.shape[1], n_occ), dtype=np.complex128)
    for ix in range(nk):
        kfs = np.column_stack([np.full(nk, ix / nk), np.arange(nk) / nk, np.zeros(nk)])
        ph = np.exp(2j * np.pi * (kfs @ R.T)) / deg[None, :]
        Hk = np.tensordot(ph, H, axes=([1], [0]))
        Hk = 0.5 * (Hk + np.swapaxes(Hk.conj(), -1, -2))
        _, V = np.linalg.eigh(Hk)
        u_grid[ix] = V[:, :, :n_occ]
    tot = 0.0
    for ix in range(nk):
        ix1 = (ix + 1) % nk
        for iy in range(nk):
            iy1 = (iy + 1) % nk
            U1 = np.linalg.det(u_grid[ix, iy].conj().T @ u_grid[ix1, iy])
            U2 = np.linalg.det(u_grid[ix1, iy].conj().T @ u_grid[ix1, iy1])
            U3 = np.linalg.det(u_grid[ix1, iy1].conj().T @ u_grid[ix, iy1])
            U4 = np.linalg.det(u_grid[ix, iy1].conj().T @ u_grid[ix, iy])
            tot += np.angle(U1 * U2 * U3 * U4)
    return float(tot / (2.0 * np.pi))


def wilson_loop_z2_2d(nk1, nk2, n_occ, R, deg, H):
    k2s = np.linspace(0.0, 0.5, nk2)
    wcc = np.zeros((nk2, n_occ), dtype=float)
    for j, k2 in enumerate(k2s):
        kfs = np.column_stack([np.arange(nk1) / nk1, np.full(nk1, k2), np.zeros(nk1)])
        ph = np.exp(2j * np.pi * (kfs @ R.T)) / deg[None, :]
        Hk = np.tensordot(ph, H, axes=([1], [0]))
        Hk = 0.5 * (Hk + np.swapaxes(Hk.conj(), -1, -2))
        _, V = np.linalg.eigh(Hk)
        U_occ = V[:, :, :n_occ]
        W = np.eye(n_occ, dtype=np.complex128)
        for i in range(nk1):
            M = U_occ[i].conj().T @ U_occ[(i + 1) % nk1]
            u, _, vh = np.linalg.svd(M)
            W = W @ (u @ vh)
        wcc[j] = np.sort(np.angle(np.linalg.eigvals(W)) / (2.0 * np.pi))
    z2 = 0
    for j in range(nk2 - 1):
        th, th2 = wcc[j], wcc[j + 1]
        g1 = np.diff(np.append(th, th[0] + 1.0)); ig1 = int(np.argmax(g1))
        m1 = th[ig1] + 0.5 * g1[ig1]; m1 -= 1.0 if m1 >= 0.5 else 0.0
        g2 = np.diff(np.append(th2, th2[0] + 1.0)); ig2 = int(np.argmax(g2))
        m2 = th2[ig2] + 0.5 * g2[ig2]; m2 -= 1.0 if m2 >= 0.5 else 0.0
        d = (m2 - m1 + 0.5) % 1.0 - 0.5
        if d > 0:
            z2 += sum(1 for x in th2 if 0 < ((x - m1) % 1.0) < d)
        else:
            z2 += sum(1 for x in th2 if 0 < ((m1 - x) % 1.0) < (-d))
    return int(z2 % 2)


def run_check(out_dir, spin_down_dir=None, kgrid=None):
    rep_p = os.path.join(out_dir, "report.json")
    tb_p = os.path.join(out_dir, "wannier90_tb.dat")
    hr_p = os.path.join(out_dir, "wannier90_hr.dat")
    rep = json.load(open(rep_p)) if os.path.isfile(rep_p) else {}
    if os.path.isfile(tb_p):
        A, B, vol, nw, R, deg, H, pos = read_tb(tb_p)
    else:
        raise FileNotFoundError(f"Missing wannier90_tb.dat in {out_dir}")
    ef = float(rep.get("fermi_energy_eV", 0.0))
    mesh = rep.get("kmesh") or [4, 4, 1]
    per_axes = [i for i in range(3) if mesh[i] > 1]
    ndim = len(per_axes)
    is_soc = (rep.get("spin_mode") == "noncollinear")
    is_nc_mag = (rep.get("spin_mode") == "noncollinear_magnetic")
    is_collinear = (rep.get("spin_mode") == "collinear")
    a_norms = [float(np.linalg.norm(A[i])) for i in range(3)]
    out = {
        "model_dir": os.path.abspath(out_dir),
        "num_wann": nw,
        "dimension": ndim,
        "spin_mode": rep.get("spin_mode", "spinless"),
        "fermi_energy_eV": ef,
        "position_operator": rep.get("position_operator", "unknown"),
        "hr_realspace_decay": audit_hr_decay(R, H, A),
    }
    if is_soc:
        rng_trs = np.random.default_rng(20261211)
        k_trs = np.zeros((64, 3))
        for ax in per_axes:
            k_trs[:, ax] = rng_trs.uniform(0.05, 0.45, size=64)
        e_p = eval_H_batch(k_trs, R, deg, H)
        e_m = eval_H_batch(-k_trs, R, deg, H)
        out["trs_audit"] = {
            "offgrid_k_minus_k_max_diff_meV": float("{:.3e}".format(float(np.max(np.abs(e_p - e_m))) * 1000.0)),
            "trs_optimization_constrained": rep.get("trs_optimization_constrained"),
            "trs_subspace_defect": rep.get("trs_subspace_defect"),
        }
    if is_nc_mag and isinstance(rep.get("spin_moment_vector_muB"), dict):
        out["noncollinear_magnet"] = rep["spin_moment_vector_muB"]

    # Sample BZ grid
    if ndim == 1:
        nk = kgrid or 200
        g = np.linspace(0, 1, nk, endpoint=False)
        kfs = np.zeros((nk, 3)); kfs[:, per_axes[0]] = g
    elif ndim == 2:
        nk = kgrid or 48
        g = np.linspace(0, 1, nk, endpoint=False)
        gx, gy = np.meshgrid(g, g, indexing="ij")
        kfs = np.zeros((gx.size, 3))
        kfs[:, per_axes[0]] = gx.ravel(); kfs[:, per_axes[1]] = gy.ravel()
    else:
        nk = kgrid or 20
        g = np.linspace(0, 1, nk, endpoint=False)
        gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
        kfs = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    E = eval_H_batch(kfs, R, deg, H)
    occ_k = np.sum(E <= ef, axis=1)
    n_occ_min, n_occ_max = int(np.min(occ_k)), int(np.max(occ_k))
    is_gapped = (n_occ_min == n_occ_max) and (0 < n_occ_min < nw)

    if is_gapped:
        n_occ = n_occ_min
        vbm = float(np.max(E[:, n_occ - 1]))
        cbm = float(np.min(E[:, n_occ]))
        gap = cbm - vbm
        iv = int(np.argmax(E[:, n_occ - 1]))
        ic = int(np.argmin(E[:, n_occ]))
        kv, kc = kfs[iv], kfs[ic]
        e_kc = eval_H_batch(kc[None, :], R, deg, H)[0]
        is_direct = bool((float(e_kc[n_occ] - e_kc[n_occ - 1]) - gap) < 0.005)
        out["electronic_phase"] = "insulator_or_semiconductor"
        out["semiconductor"] = {
            "n_occ_in_model": n_occ,
            "gap_eV": round(gap, 4),
            "direct": is_direct,
            "vbm_kfrac": [round(float(x), 4) for x in kv],
            "cbm_kfrac": [round(float(x), 4) for x in kc],
            "m_e_over_m0": effective_mass_at(kc, n_occ, R, deg, H, A, B, dims=tuple(per_axes)),
            "m_h_over_m0": effective_mass_at(kv, n_occ - 1, R, deg, H, A, B, dims=tuple(per_axes)),
        }
        if ndim == 2 and per_axes == [0, 1]:
            kK1 = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
            kK2 = np.array([1.0 / 3.0, -1.0 / 3.0, 0.0])
            om_f1, om_d1 = kubo_berry_z(kK1, n_occ, A, R, deg, H, pos)
            om_f2, om_d2 = kubo_berry_z(kK2, n_occ, A, R, deg, H, pos)
            if abs(om_d2) > abs(om_d1):
                kK, om_full, om_dd = kK2, om_f2, om_d2
            else:
                kK, om_full, om_dd = kK1, om_f1, om_d1
            om_full_m, om_dd_m = kubo_berry_z(-kK, n_occ, A, R, deg, H, pos)
            chern = fhs_chern_2d(36, n_occ, R, deg, H)
            out["berry_2d"] = {
                "K_frac": [round(float(x), 4) for x in kK],
                "Omega_z_K_full_TB_A2": round(om_full, 3),
                "Omega_z_K_dH_only_A2": round(om_dd, 3),
                "TRS_antisymmetry_err_A2": float("{:.2e}".format(abs(om_full + om_full_m))),
                "total_Chern": round(chern, 6),
            }
            if is_soc:
                trims = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], dtype=float)
                Et = eval_H_batch(trims, R, deg, H)
                kram = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])) * 1000.0)
                Ek = eval_H_batch(np.array([kK]), R, deg, H)[0]
                vbm_spl = float((Ek[n_occ - 1] - Ek[n_occ - 2]) * 1000.0) if n_occ >= 2 else 0.0
                out["soc_2d"] = {
                    "Kramers_max_splitting_TRIMs_meV": round(kram, 4),
                    "VBM_SOC_splitting_K_meV": round(vbm_spl, 2),
                    "Z2_invariant": wilson_loop_z2_2d(32, 33, n_occ, R, deg, H),
                }
    elif ndim == 2 and max(a_norms[per_axes[0]], a_norms[per_axes[1]]) > 20.0:
        # Moire supercell flat-band analysis
        med = np.median(E, axis=0)
        ib = int(np.sum(med <= ef))
        lo_i = max(0, ib - 2); hi_i = min(nw, lo_i + 4)
        Ef_bands = E[:, lo_i:hi_i] - ef
        bw_meV = float((np.max(Ef_bands) - np.min(Ef_bands)) * 1000.0)
        out["electronic_phase"] = "moire_flat_band"
        out["moire"] = {
            "moire_lattice_A": round(a_norms[per_axes[0]], 2),
            "flat_band_width_meV": round(bw_meV, 2),
            "flat_band_range_meV": [round(float(np.min(Ef_bands) * 1000.0), 2),
                                    round(float(np.max(Ef_bands) * 1000.0), 2)],
        }
    else:
        # Metal: use incommensurate random Monte Carlo (4000 pts) to avoid training-mesh aliasing
        rng = np.random.default_rng(20261210)
        n_mc = 4000
        kmc = np.zeros((n_mc, 3))
        for ax in per_axes:
            kmc[:, ax] = rng.random(n_mc)
        Em, vel = eval_E_vel_batch(kmc, R, deg, H, A)
        spin_fac = 1.0 if (is_soc or is_collinear or is_nc_mag) else 2.0
        sigma = 0.08
        N_ef = float(spin_fac * np.mean(np.sum(np.exp(-0.5 * ((Em - ef) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), axis=1)))
        kT = 0.04
        xf = np.clip((Em - ef) / kT, -50, 50)
        df = np.exp(xf) / (kT * (1.0 + np.exp(xf)) ** 2)
        v2 = np.mean(vel[:, :, per_axes] ** 2, axis=2)
        wp = float(np.sqrt(max(0.0, spin_fac * E2_OVER_EPS0 / vol * np.mean(np.sum(v2 * df, axis=1)))))
        out["electronic_phase"] = "metal"
        out["metal"] = {
            "mc_points": n_mc,
            "N_Ef_states_per_eV_cell": round(N_ef, 3),
            "hbar_omega_p_eV": round(wp, 3),
            "n_occ_in_model": round(float(np.mean(np.sum(Em <= ef, axis=1))), 4),
        }
        if spin_down_dir and os.path.isfile(os.path.join(spin_down_dir, "wannier90_tb.dat")):
            _, _, _, _, Rd, degd, Hd, _ = read_tb(os.path.join(spin_down_dir, "wannier90_tb.dat"))
            rep_d = json.load(open(os.path.join(spin_down_dir, "report.json"))) if os.path.isfile(os.path.join(spin_down_dir, "report.json")) else {}
            Ed, veld = eval_E_vel_batch(kmc, Rd, degd, Hd, A)
            N_dn = float(np.mean(np.sum(np.exp(-0.5 * ((Ed - ef) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), axis=1)))
            occ_up = float(np.mean(np.sum(Em <= ef, axis=1))) + rep.get("semicore_excluded_bands", 0)
            occ_dn = float(np.mean(np.sum(Ed <= ef, axis=1))) + rep_d.get("semicore_excluded_bands", 0)
            xfd = np.clip((Ed - ef) / kT, -50, 50)
            dfd = np.exp(xfd) / (kT * (1.0 + np.exp(xfd)) ** 2)
            v2d = np.mean(veld[:, :, per_axes] ** 2, axis=2)
            wp_tot = float(np.sqrt(max(0.0, E2_OVER_EPS0 / vol * (
                np.mean(np.sum(v2 * df, axis=1)) + np.mean(np.sum(v2d * dfd, axis=1))))))
            out["ferromagnet"] = {
                "magnetic_moment_muB_per_cell": round(occ_up - occ_dn, 4),
                "N_up_Ef_per_cell": round(N_ef, 3),
                "N_dn_Ef_per_cell": round(N_dn, 3),
                "spin_polarization_at_Ef": round((N_ef - N_dn) / max(N_ef + N_dn, 1e-12), 3),
                "total_hbar_omega_p_eV": round(wp_tot, 3),
            }
    return out


def main():
    ap = argparse.ArgumentParser(description="Compute downstream physical properties from an AutoWannier output directory.")
    ap.add_argument("out_dir", help="AutoWannier output directory containing wannier90_tb.dat and report.json")
    ap.add_argument("--spin-down", dest="spin_down", default=None, help="Optional spin-down output dir for collinear ferromagnet")
    ap.add_argument("--kgrid", type=int, default=None, help="Override uniform BZ sampling density per axis")
    ap.add_argument("--out", default=None, help="Write JSON output path (defaults to <out_dir>/physics_check.json)")
    args = ap.parse_args()
    res = run_check(args.out_dir, spin_down_dir=args.spin_down, kgrid=args.kgrid)
    out_path = args.out or os.path.join(args.out_dir, "physics_check.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
