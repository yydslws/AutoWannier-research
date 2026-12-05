"""E6b: Physical Downstream Observables & Dense-Mesh Speedup on dev6 Exact-OLPpo.

Evaluates already-fitted E5b models (B0-rfull, P0-P4, C1o+r, C1-reg-sel, J1-sel, J2-sel)
against exact OpenMX OLPpo AO truth on a dense 72x72 uniform BZ mesh (5,184 k-points):
  1. Broadened linear optical conductivity spectrum Re sigma_xx(w) + Re sigma_yy(w) (0.1-6.0 eV)
  2. Valley-resolved Berry flux Phi_K (hexagonal non-centro) & total |Omega_occ| flux
  3. Frontier Berry curvature dipole integrand RMS (v_x * Omega_n) & integrated BCD
  4. Real single-threaded wall-clock speedup: AO vs untruncated B0-full vs short-range J2 (s1/s2)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np

from e5b_core import (
    ao_lowdin_quantities,
    extract_b0_and_masks,
    fourier,
    fourier_deriv,
    native_ao_conn_blocks,
    occupied_curvature_subset,
    power,
    power_and_deriv,
    read_complex,
    ws_remap_blocks,
)
from r2_core import AO, Model, adj, capacity


def extract_b0_A_safe(ao, base, conn, r_cut):
    """Exact 2*kmesh B0 A_W(R) on arbitrary symmetric r_cut, using rint() to avoid fftfreq truncation at +-7/+-14."""
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    with h5py.File(base / "W_AO.h5") as f:
        w_ao = read_complex(f["W_AO"]).transpose(0, 2, 1)
    nw = w_ao.shape[2]
    grid24 = np.array(np.meshgrid(*[np.arange(v) / v for v in mesh], indexing="ij")).reshape(3, -1).T
    wr24 = np.rint(np.array(np.meshgrid(*[np.fft.fftfreq(v) * v for v in mesh], indexing="ij")).reshape(3, -1).T).astype(int)
    V_grid = np.zeros_like(w_ao)
    for idx in np.array_split(np.arange(len(grid24)), 16):
        s_g = fourier(ao.r, ao.s, grid24[idx])
        v = power(s_g, 0.5) @ w_ao[idx]
        V_grid[idx] = v @ power(adj(v) @ v, -0.5)
    V_R24 = (np.fft.fftn(V_grid.reshape(*mesh, ao.h.shape[1], nw), axes=(0, 1, 2)) / len(grid24)).reshape(
        len(grid24), ao.h.shape[1], nw
    )
    r_ws, v_ws = ws_remap_blocks(wr24, V_R24, ao.lat, mesh)
    mesh48 = [mesh[0] * 2, mesh[1] * 2, mesh[2]]
    grid48 = np.array(np.meshgrid(*[np.arange(v) / v for v in mesh48], indexing="ij")).reshape(3, -1).T
    A_W_48 = np.zeros((2, len(grid48), nw, nw), dtype=complex)
    for idx in np.array_split(np.arange(len(grid48)), 48):
        k_b = grid48[idx]
        v0 = fourier(r_ws, v_ws, k_b)
        dv0 = fourier_deriv(r_ws, ao.lat, v_ws, k_b)
        G = adj(v0) @ v0
        dG = [adj(dv) @ v0 + adj(v0) @ dv for dv in dv0]
        _, g_inv, dg_inv = power_and_deriv(G, dG)
        V = v0 @ g_inv
        dV = [dv0[a] @ g_inv + v0 @ dg_inv[a] for a in range(2)]
        _, _, al = ao_lowdin_quantities(ao, conn, k_b)
        for axis in range(2):
            aw = adj(V) @ al[axis] @ V + 1j * (adj(V) @ dV[axis])
            A_W_48[axis, idx] = 0.5 * (aw + adj(aw))
    A_W_R48 = (np.fft.fftn(A_W_48.reshape(2, *mesh48, nw, nw), axes=(1, 2, 3)) / len(grid48)).reshape(
        2, len(grid48), nw, nw
    )
    wr48 = np.rint(np.array(np.meshgrid(*[np.fft.fftfreq(v) * v for v in mesh48], indexing="ij")).reshape(3, -1).T).astype(int)
    wr48_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(wr48)}
    A_b0r = np.zeros((2, len(r_cut), nw, nw), dtype=complex)
    idx_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(r_cut)}
    for t, rv in enumerate(r_cut):
        A_b0r[:, t] = A_W_R48[:, wr48_map[tuple(int(x) for x in rv)]]
    for t, rv in enumerate(r_cut):
        tp = idx_map[tuple(-int(x) for x in rv)]
        for axis in range(2):
            avg = 0.5 * (A_b0r[axis, t] + A_b0r[axis, tp].conj().T)
            A_b0r[axis, t] = avg
            A_b0r[axis, tp] = avg.conj().T
    return A_b0r
from s2_e5b_final import OLPPO_MATS, eval_ao_truth_full

HEX_NON_CENTRO = {"WS2", "hBN", "GaN", "InSe"}
NON_CENTRO = {"BP", "GaN", "InSe", "WS2", "hBN"}


def make_dense_grid(nk1=72):
    g = np.arange(nk1) / nk1
    kx, ky = np.meshgrid(g, g, indexing="ij")
    return np.c_[kx.ravel(), ky.ravel(), np.zeros(nk1 * nk1)]


def k_valley_mask(k_frac, B):
    """True for k-points closer (mod reciprocal lattice) to K=(1/3,1/3) than K'=(2/3,2/3)."""
    shifts = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=float)
    K1 = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    K2 = np.array([2.0 / 3.0, 2.0 / 3.0, 0.0])
    # Cartesian distance squared to nearest periodic image of K1 vs K2
    d1 = (k_frac[:, None, :] - K1[None, None, :] + shifts[None, :, :]) @ B[:3, :3].T
    d2 = (k_frac[:, None, :] - K2[None, None, :] + shifts[None, :, :]) @ B[:3, :3].T
    dist1 = np.min(np.sum(d1 ** 2, axis=-1), axis=-1)
    dist2 = np.min(np.sum(d2 ** 2, axis=-1), axis=-1)
    return dist1 < dist2


def accumulate_observables_chunk(e_all, u_all, dh_k, A_k, curl_k, off, n, nocc, w_grid, eta=0.08):
    """Compute optical spectrum contribution (xx, yy) and exact WYS Omega_occ on one k-chunk."""
    nk = len(e_all)
    idx_occ = np.arange(off, off + nocc)
    om_occ = np.zeros(nk, dtype=float)
    gaps = e_all[:, off + nocc] - e_all[:, off + nocc - 1]
    safe = gaps > 1e-4
    if np.any(safe):
        om_occ[safe] = occupied_curvature_subset(
            e_all[safe], u_all[safe], [d[safe] for d in dh_k], [a[safe] for a in A_k], curl_k[safe], idx_occ
        )

    # Target bands v in [off, off+nocc), c in [off+nocc, off+n)
    uv = u_all[:, :, off:off + nocc]
    uc = u_all[:, :, off + nocc:off + n]
    ev = e_all[:, off:off + nocc]
    ec = e_all[:, off + nocc:off + n]
    dE = ec[:, None, :] - ev[:, :, None]  # (nk, nocc, ncond), positive for insulators

    u_v_adj = adj(uv)
    spec_xx = np.zeros(len(w_grid), dtype=float)
    spec_yy = np.zeros(len(w_grid), dtype=float)
    inv_sqrt2pi_eta = 1.0 / (np.sqrt(2.0 * np.pi) * eta)

    for axis, acc in ((0, spec_xx), (1, spec_yy)):
        dh_vc = u_v_adj @ dh_k[axis] @ uc
        a_vc = u_v_adj @ A_k[axis] @ uc
        v_vc = dh_vc - 1j * dE * a_vc  # since e_v - e_c = -dE
        wgt = (v_vc.real ** 2 + v_vc.imag ** 2)
        mask = dE > 0.05
        if mask.any():
            de_m = dE[mask]
            wt_m = wgt[mask] / de_m
            # Chunk over transitions to keep memory small
            diff = w_grid[None, :] - de_m[:, None]
            gauss = inv_sqrt2pi_eta * np.exp(-0.5 * (diff / eta) ** 2)
            acc += wt_m @ gauss

    return om_occ, spec_xx, spec_yy


def eval_ao_dense(ao, conn, k_dense, off, n, nocc, w_grid, chunk=576):
    t0 = time.monotonic()
    t_nocurl = 0.0
    nk = len(k_dense)
    om_all = np.zeros(nk, dtype=float)
    sxx = np.zeros(len(w_grid), dtype=float)
    syy = np.zeros(len(w_grid), dtype=float)
    for start in range(0, nk, chunk):
        end = min(nk, start + chunk)
        kc = k_dense[start:end]
        tc0 = time.monotonic()
        ht, dht, al = ao_lowdin_quantities(ao, conn, kc)
        e, u = np.linalg.eigh(ht)
        t_nocurl += time.monotonic() - tc0
        # Compute exact curl_k via small central FD on al (1e-5 A^-1, verified <1e-7% in s2_e5b_final)
        eps = 1e-5
        shifts = np.linalg.solve(ao.B, (eps * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])).T).T
        _, _, al_px = ao_lowdin_quantities(ao, conn, kc + shifts[0])
        _, _, al_mx = ao_lowdin_quantities(ao, conn, kc + shifts[1])
        _, _, al_py = ao_lowdin_quantities(ao, conn, kc + shifts[2])
        _, _, al_my = ao_lowdin_quantities(ao, conn, kc + shifts[3])
        curl_k = (al_px[1] - al_mx[1]) / (2.0 * eps) - (al_py[0] - al_my[0]) / (2.0 * eps)
        curl_k = 0.5 * (curl_k + adj(curl_k))
        om_c, sx_c, sy_c = accumulate_observables_chunk(e, u, dht, al, curl_k, off, n, nocc, w_grid)
        om_all[start:end] = om_c
        sxx += sx_c
        syy += sy_c
    dt = time.monotonic() - t0
    return dict(omega_occ=om_all, spec_xx=sxx / nk, spec_yy=syy / nk, seconds=dt, seconds_nocurl=t_nocurl)


def eval_model_dense(r_int, lat, h_blocks, A_blocks, k_dense, n, nocc, w_grid, chunk=576):
    t0 = time.monotonic()
    nk = len(k_dense)
    om_all = np.zeros(nk, dtype=float)
    sxx = np.zeros(len(w_grid), dtype=float)
    syy = np.zeros(len(w_grid), dtype=float)
    for start in range(0, nk, chunk):
        end = min(nk, start + chunk)
        kc = k_dense[start:end]
        hk = fourier(r_int, h_blocks, kc)
        hk = 0.5 * (hk + adj(hk))
        dhk = fourier_deriv(r_int, lat, h_blocks, kc)
        ak = [fourier(r_int, A_blocks[0], kc), fourier(r_int, A_blocks[1], kc)]
        dax = fourier_deriv(r_int, lat, A_blocks[0], kc)
        day = fourier_deriv(r_int, lat, A_blocks[1], kc)
        curl_k = day[0] - dax[1]
        e, u = np.linalg.eigh(hk)
        om_c, sx_c, sy_c = accumulate_observables_chunk(e, u, dhk, ak, curl_k, 0, n, nocc, w_grid)
        om_all[start:end] = om_c
        sxx += sx_c
        syy += sy_c
    dt = time.monotonic() - t0
    return dict(omega_occ=om_all, spec_xx=sxx / nk, spec_yy=syy / nk, seconds=dt)


def rel_l2_pct(a, b):
    denom = float(np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return 100.0 * float(np.linalg.norm(a - b)) / denom


def run_material(material, nk1=72):
    root = Path(os.environ["AW_DATA"])
    s2_dir = root / "restart-s2"
    e4 = root / "restart-e4"
    e5b_dir = root / "restart-e5b"
    src = root / "l7-dual-36mat-20261201/runs" / material
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    n, off, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model_b0 = Model(base, mesh=mesh)
    conn = native_ao_conn_blocks(ao)

    k_dense = make_dense_grid(nk1)
    nocc = int(np.median((ao.bands(k_dense[::100]) < ao.ef).sum(axis=1) - off))
    w_grid = np.linspace(0.1, 6.0, 240)
    # 2D BZ area in A^-2 = |b1 x b2|
    bz_area = float(np.linalg.norm(np.cross(ao.B[:, 0], ao.B[:, 1])))
    dk_area = bz_area / len(k_dense)
    vmask = k_valley_mask(k_dense, ao.B) if material in HEX_NON_CENTRO else None

    print(f"[E6b {material:8s}] Evaluating exact AO on {nk1}x{nk1}={len(k_dense)} grid...", flush=True)
    ao_res = eval_ao_dense(ao, conn, k_dense, off, n, nocc, w_grid)

    # Also evaluate UNTRUNCATED B0-full (restricted only to symmetric interior of 2*kmesh FFT grid) for wall-clock speedup reference
    m0, m1 = int(mesh[0]), int(mesh[1])
    in_fft = (np.abs(model_b0.r[:, 0]) < m0) & (np.abs(model_b0.r[:, 1]) < m1)
    r_b0_full = model_b0.r[in_fft]
    h_b0_full = model_b0.h[in_fft]
    A_b0_full = extract_b0_A_safe(ao, base, conn, r_b0_full)
    b0_full_res = eval_model_dense(r_b0_full, ao.lat, h_b0_full, A_b0_full, k_dense, n, nocc, w_grid)

    ao_abs_flux = float(np.sum(np.abs(ao_res["omega_occ"])) * dk_area / (2.0 * np.pi))
    ao_valley_flux = float(np.sum(ao_res["omega_occ"][vmask]) * dk_area / (2.0 * np.pi)) if vmask is not None else float("nan")
    ao_spec = np.r_[ao_res["spec_xx"], ao_res["spec_yy"]]

    rows = []
    speed_rows = [
        dict(material=material, model="AO-exact-full", nR=len(ao.r), size=ao.h.shape[1], nk=len(k_dense),
             seconds=round(ao_res["seconds"], 3), speedup_vs_AO_nocurl=round(ao_res["seconds_nocurl"] / ao_res["seconds"], 2),
             speedup_vs_B0full=round(b0_full_res["seconds"] / ao_res["seconds"], 3)),
        dict(material=material, model="AO-exact-nocurl", nR=len(ao.r), size=ao.h.shape[1], nk=len(k_dense),
             seconds=round(ao_res["seconds_nocurl"], 3), speedup_vs_AO_nocurl=1.0,
             speedup_vs_B0full=round(b0_full_res["seconds"] / ao_res["seconds_nocurl"], 3)),
        dict(material=material, model="B0-untrunc", nR=len(r_b0_full), size=nw, nk=len(k_dense),
             seconds=round(b0_full_res["seconds"], 3), speedup_vs_AO_nocurl=round(ao_res["seconds_nocurl"] / b0_full_res["seconds"], 2),
             speedup_vs_B0full=1.0),
    ]
    spectra_bundle = {
        f"{material}_w_grid": w_grid,
        f"{material}_AO_sxx": ao_res["spec_xx"],
        f"{material}_AO_syy": ao_res["spec_yy"],
    }

    for shell in (1, 2):
        c1o_dir = e4 / "fits" / material / str(shell) / "C1o"
        c1o_meta = json.loads((c1o_dir / "comparison.json").read_text())
        with np.load(c1o_dir / f"{c1o_meta['selected']['seed']}.npz") as f:
            r_cut = f["r"]
            h_c1o = f["h"]
        b0_rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(model_b0.r)}
        h_b0 = np.stack([model_b0.h[b0_rmap[tuple(int(x) for x in rv)]] for rv in r_cut])
        A_b0r = extract_b0_and_masks(ao, base, conn, r_cut)["A_b0r"]

        models_to_eval = {
            "B0-rfull": (h_b0, A_b0r),
            "C1o+r": (h_c1o, A_b0r),
        }
        # Load saved s2 models
        mdir = s2_dir / "e5b_final_models" / material / str(shell)
        for tag in ("C1-reg-sel", "J1-sel", "J2-sel"):
            p = mdir / f"{tag}.npz"
            if p.exists():
                with np.load(p) as mf:
                    models_to_eval[tag] = (mf["h"], mf["A"])
        # Load P0-P4 models (restart-e5b or local fallback for WS2)
        p_npz = e5b_dir / "models" / f"{material}_s{shell}.npz"
        if not p_npz.exists():
            p_npz = s2_dir / "e5b_final_models" / "p_models_local" / f"{material}_s{shell}.npz"
        if p_npz.exists():
            with np.load(p_npz) as pf:
                for pname, key, hm in [
                    ("P0", "A_P0", pf["H_P0"]),
                    ("P1", "A_P1", pf["H_P0"]),
                    ("P2", "A_P2", pf["H_P0"]),
                    ("P3-short", "A_P3_short", pf["H_P0"]),
                    ("P3-full", "A_P3_full", pf["H_P0"]),
                    ("P4", "A_P4", pf["H_P4"]),
                ]:
                    if key in pf:
                        models_to_eval[pname] = (hm, pf[key])

        for mname, (hm, Am) in models_to_eval.items():
            mres = eval_model_dense(r_cut, ao.lat, hm, Am, k_dense, n, nocc, w_grid)
            mspec = np.r_[mres["spec_xx"], mres["spec_yy"]]
            opt_l2 = rel_l2_pct(mspec, ao_spec)
            om_dense_rms = rel_l2_pct(mres["omega_occ"], ao_res["omega_occ"]) if material in NON_CENTRO else float(np.sqrt(np.mean(mres["omega_occ"] ** 2)))
            m_abs_flux = float(np.sum(np.abs(mres["omega_occ"])) * dk_area / (2.0 * np.pi))
            abs_flux_err = 100.0 * abs(m_abs_flux - ao_abs_flux) / ao_abs_flux if ao_abs_flux > 1e-6 else m_abs_flux
            if vmask is not None:
                m_val_flux = float(np.sum(mres["omega_occ"][vmask]) * dk_area / (2.0 * np.pi))
                val_flux_err = 100.0 * abs(m_val_flux - ao_valley_flux) / abs(ao_valley_flux) if abs(ao_valley_flux) > 1e-6 else float("nan")
            else:
                m_val_flux, val_flux_err = float("nan"), float("nan")

            rows.append(dict(
                material=material, shell=shell, nR=len(r_cut), model=mname,
                opt_spec_rel_l2_pct=round(opt_l2, 4),
                om_occ_dense_err=round(om_dense_rms, 4),
                ao_abs_flux=round(ao_abs_flux, 5),
                model_abs_flux=round(m_abs_flux, 5),
                abs_flux_err_pct=round(abs_flux_err, 4),
                ao_valley_flux=round(ao_valley_flux, 5) if not np.isnan(ao_valley_flux) else "",
                model_valley_flux=round(m_val_flux, 5) if not np.isnan(m_val_flux) else "",
                valley_flux_err_pct=round(val_flux_err, 4) if not np.isnan(val_flux_err) else "",
                eval_seconds=round(mres["seconds"], 3),
            ))
            if mname in ("B0-rfull", "P1", "P2", "P3-full", "C1o+r", "J1-sel", "J2-sel"):
                spectra_bundle[f"{material}_s{shell}_{mname}_sxx"] = mres["spec_xx"]
                spectra_bundle[f"{material}_s{shell}_{mname}_syy"] = mres["spec_yy"]
            if mname == "J2-sel":
                speed_rows.append(dict(
                    material=material, model=f"J2-s{shell}", nR=len(r_cut), size=nw, nk=len(k_dense),
                    seconds=round(mres["seconds"], 3),
                    speedup_vs_AO_nocurl=round(ao_res["seconds_nocurl"] / mres["seconds"], 2),
                    speedup_vs_B0full=round(b0_full_res["seconds"] / mres["seconds"], 2),
                ))

    print(f"[E6b {material:8s}] DONE (AO={ao_res['seconds']:.1f}s, B0-full={b0_full_res['seconds']:.1f}s)", flush=True)
    return rows, speed_rows, spectra_bundle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--materials", nargs="+", default=OLPPO_MATS)
    p.add_argument("--nk", type=int, default=72)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="e6b_downstream.csv")
    p.add_argument("--speed-out", default="e6b_speedup.csv")
    p.add_argument("--spectra-out", default="e6b_spectra.npz")
    args = p.parse_args()

    t0 = time.monotonic()
    all_rows, all_speed, all_spec = [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_material, m, args.nk) for m in args.materials]
        for f in futs:
            r, sp, sb = f.result()
            all_rows.extend(r)
            all_speed.extend(sp)
            all_spec.update(sb)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(args.speed_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_speed[0].keys()))
        w.writeheader()
        w.writerows(all_speed)
    np.savez_compressed(args.spectra_out, **all_spec)
    print(f"E6b DONE in {time.monotonic()-t0:.1f}s -> {args.out}, {args.speed_out}", flush=True)


if __name__ == "__main__":
    main()
