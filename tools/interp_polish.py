#!/usr/bin/env python3
"""Tasks 19/22: optimise a built Wannier model directly for its INTERPOLATED spectrum at a few
auxiliary AO k-points (never the independent off-grid evaluation points).

Model: H_k = A_k E_k A_k^+ with A_k = W_k [F_k; B_k] (rows): F_k = frozen outer states (kept exact),
B_k = free directions in the non-frozen outer space, W_k = gauge. Interpolation
H(q) = sum_k phi_qk H_k, phi_qk = (1/Nk) sum_R e^{2 pi i (q-k).R} / deg(R) over the model's own WS set.
Loss = fit of interpolated vs AO eigenvalues in a buffered window at aux points (1-to-1 order-preserving)
     + soft state-count match in the strict window at aux points
     + penalty for non-frozen eigenvalues entering the window at build points (no new ghosts)
     + optional long-range penalty sum_R (|R|/R_half)^4 ||H(R)||^2 (task 20).
Riemannian descent: Cayley steps for W_k, QR retraction for B_k, Armijo backtracking.

usage: interp_polish.py --model-dir D --cache-dir C --aux random:16|disagree:16 [--models M1,M2,...]
                        [--iters 150] [--lam-count 1e-3] [--lam-build 1e-3] [--mu-range 0] --out O
"""
from __future__ import annotations

import argparse, glob, json, os, shutil, sys, time
import h5py
import numpy as np

T = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [T, os.path.dirname(T)]
from physics.wannier_io import eval_hr_bloch, read_wannier_hr  # noqa: E402
from offgrid_metrics import match_1to1_order_preserving  # noqa: E402
from adaptive_downfold_core import write_hr_from_blocks  # noqa: E402

TAU, BUF = 0.01, 0.05


def sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def soft_win(e, lo, hi):
    a, b = sig((e - lo) / TAU), sig((hi - e) / TAU)
    return a * b, (a * (1 - a) * b - a * b * (1 - b)) / TAU


def cache_energies(cdir, nb):
    out = {}
    for f in glob.glob(os.path.join(cdir, "k_*.h5")):
        with h5py.File(f, "r") as h:
            if int(h["nb"][()]) != nb:
                continue
            k, e = np.array(h["k"][()]), np.array(h["energy"][()])
        for kk in (k, -k):
            out[tuple(np.round(np.mod(kk, 1.0), 6) % 1.0)] = e
    return out


def canon(k):
    return tuple(np.round(np.mod(np.asarray(k, float), 1.0), 6) % 1.0)


class Model:
    def __init__(self, d, cdir):
        rep = json.load(open(os.path.join(d, "report.json")))
        sc = json.load(open(os.path.join(d, "scdm_config.json")))
        self.ef = float(sc["fermi_level"])
        self.win = tuple(float(x) for x in rep.get("target_window_eV") or (np.array(sc["scdm_frozen_bounds"]) + self.ef))
        fb = sc.get("scdm_frozen_bounds")
        self.frz = (self.ef + fb[0], self.ef + fb[1]) if fb else self.win
        self.nw, R, self.deg, Hr = read_wannier_hr(os.path.join(d, "wannier90_hr.dat"))
        self.R = R.astype(float)
        with h5py.File(os.path.join(d, "U_optimized.h5")) as f:
            A0 = np.array(f["U_optimized"][()])           # (nk, nw, nb), rows orthonormal
        with h5py.File(os.path.join(d, "H_k_wann.h5")) as f:
            Hk = np.conj(np.array(f["H_k_wann"][()]))     # column-major HDF5: Python sees conj(H_k)
        km = [int(x) for x in rep["kmesh"]]
        mesh = np.array([[i / km[0], j / km[1], l / km[2]] for i in range(km[0]) for j in range(km[1]) for l in range(km[2])])
        # k order of the run: match each H_k_wann to H(k) rebuilt from hr (k and -k differ unless real)
        Hk_hr = self._bloch(Hr, mesh)
        order = [int(np.argmin([np.linalg.norm(Hk[i] - Hk_hr[j]) for j in range(len(mesh))])) for i in range(len(Hk))]
        self.k = mesh[order]
        self.nk = len(self.k)
        ce = cache_energies(cdir, A0.shape[2])
        self.E = [ce[canon(k)] for k in self.k]
        self.cache = ce
        # decompose A = W [F; B]
        self.W, self.B, self.fr, self.C = [], [], [], []
        for i in range(self.nk):
            A = A0[i]
            e = self.E[i]
            fr = np.where((e >= self.frz[0]) & (e <= self.frz[1]))[0]
            C = np.setdiff1d(np.arange(len(e)), fr)
            m = self.nw - len(fr)
            _, _, vh = np.linalg.svd(A[:, C], full_matrices=False)
            B = vh[:m]
            Q = self._Q(fr, C, B, len(e))
            self.W.append(A @ Q.conj().T)
            self.B.append(B)
            self.fr.append(fr)
            self.C.append(C)
        err = max(np.linalg.norm(self.W[i] @ self._Q(self.fr[i], self.C[i], self.B[i], len(self.E[i])) - A0[i]) for i in range(self.nk))
        self.recon_err = float(err)
        Hr_my = self.HR(self.Hk_all())
        self.hr_err = float(np.max(np.abs(Hr_my - Hr)))

    def _Q(self, fr, C, B, nb):
        Q = np.zeros((self.nw, nb), dtype=complex)
        Q[np.arange(len(fr)), fr] = 1.0
        Q[len(fr):, C] = B
        return Q

    def A(self, i, W=None, B=None):
        return (self.W[i] if W is None else W) @ self._Q(self.fr[i], self.C[i], self.B[i] if B is None else B, len(self.E[i]))

    def Hk_all(self, Ws=None, Bs=None):
        out = []
        for i in range(self.nk):
            A = self.A(i, None if Ws is None else Ws[i], None if Bs is None else Bs[i])
            out.append(np.conj((A * self.E[i][None, :]) @ A.conj().T))     # Julia/hr convention
        return np.array(out)

    def HR(self, Hk):
        ph = np.exp(-2j * np.pi * (self.R @ self.k.T)) / self.nk           # (nR, nk)
        return np.einsum("rk,kab->rab", ph, Hk)

    def _bloch(self, Hr, qs):
        ph = np.exp(2j * np.pi * (np.atleast_2d(qs) @ self.R.T)) / self.deg[None, :]
        Hq = np.einsum("qr,rab->qab", ph, Hr)
        return 0.5 * (Hq + np.conj(np.swapaxes(Hq, 1, 2)))

    def phi(self, qs):
        # phi_qk = (1/Nk) sum_R e^{2pi i (q-k).R}/deg
        return np.einsum("qr,kr->qk", np.exp(2j * np.pi * (qs @ self.R.T)) / self.deg[None, :],
                         np.exp(-2j * np.pi * (self.k @ self.R.T))) / self.nk


def loss_grad(M, Ws, Bs, aux, phi, lam_c, lam_b, mu, want_grad=True):
    Hk = M.Hk_all(Ws, Bs)
    lo, hi = M.win
    G = np.zeros_like(Hk)                       # dL/dH_k
    L_fit = L_cnt = L_b = L_r = 0.0
    n_fit = max(1, sum(len(a[(a >= lo - BUF) & (a <= hi + BUF)]) for a in aux["E"]))
    for qi, a in enumerate(aux["E"]):
        Hq = np.einsum("k,kab->ab", phi[qi], Hk)
        Hq = 0.5 * (Hq + Hq.conj().T)
        ev, vec = np.linalg.eigh(Hq)
        ab = np.sort(a[(a >= lo - BUF) & (a <= hi + BUF)])
        idx = np.where((ev >= lo - BUF) & (ev <= hi + BUF))[0]
        g = np.zeros(len(ev))
        if len(ab) and len(idx):
            mi, mj = match_1to1_order_preserving(ab, ev[idx])
            for ia, jw in zip(mi, mj):
                w = 1.0 if lo <= ab[ia] <= hi else 0.3
                d = ev[idx[jw]] - ab[ia]
                L_fit += w * d * d / n_fit
                g[idx[jw]] += 2 * w * d / n_fit
        s, ds = soft_win(ev, lo, hi)
        n_ao = np.sum((a >= lo) & (a <= hi))
        dn = s.sum() - n_ao
        L_cnt += lam_c * dn * dn / len(aux["E"])
        g += lam_c * 2 * dn * ds / len(aux["E"])
        if want_grad:
            X = (vec * g[None, :]) @ vec.conj().T
            G += phi[qi].conj()[:, None, None] * X[None]          # H(q) = sum_k phi_qk H_k
    gB = [None] * M.nk
    for i in range(M.nk):                      # no new ghosts at build points (non-frozen block)
        Bc = Bs[i]
        Ec = M.E[i][M.C[i]]
        Mb = (Bc * Ec[None, :]) @ Bc.conj().T
        lam, u = np.linalg.eigh(0.5 * (Mb + Mb.conj().T))
        s, ds = soft_win(lam, lo, hi)
        L_b += lam_b * s.sum() / M.nk
        if want_grad:
            gB[i] = lam_b / M.nk * 2 * ((u * ds[None, :]) @ u.conj().T) @ Bc * Ec[None, :]
    if mu > 0:
        HR = M.HR(Hk)
        dist = np.linalg.norm(M.R, axis=1)
        f = (dist / max(dist.max() / 2, 1e-9)) ** 4
        L_r = mu * float(np.sum(f[:, None, None] * np.abs(HR) ** 2))
        if want_grad:
            G += (2 * mu / M.nk) * np.einsum("rk,rab->kab", np.exp(2j * np.pi * (M.R @ M.k.T)) * f[:, None], HR)
    L = L_fit + L_cnt + L_b + L_r
    if not want_grad:
        return L, (L_fit, L_cnt, L_b, L_r), None, None
    gW, gBt = [], []
    for i in range(M.nk):
        Gc = np.conj(G[i])                                                  # H_k = conj(A E A^+)
        Gh = 0.5 * (Gc + Gc.conj().T)
        Q = M._Q(M.fr[i], M.C[i], Bs[i], len(M.E[i]))
        A = Ws[i] @ Q
        GA = 2 * Gh @ A * M.E[i][None, :]
        S = Ws[i].conj().T @ (GA @ Q.conj().T)
        gW.append(0.5 * (S - S.conj().T))                                   # skew-Hermitian
        D = (Ws[i].conj().T @ GA)[len(M.fr[i]):, :][:, M.C[i]] + gB[i]
        Bc = Bs[i]
        gBt.append(D - 0.5 * (D @ Bc.conj().T + Bc @ D.conj().T) @ Bc)     # Stiefel (rows) tangent
    return L, (L_fit, L_cnt, L_b, L_r), gW, gBt


def step(M, Ws, Bs, gW, gB, a):
    W2, B2 = [], []
    for i in range(M.nk):
        K = a * gW[i]
        I = np.eye(K.shape[0])
        W2.append(Ws[i] @ np.linalg.solve(I + 0.5 * K, I - 0.5 * K))       # Cayley retraction
        u, _, vh = np.linalg.svd(Bs[i] - a * gB[i], full_matrices=False)
        B2.append(u @ vh)                                                    # polar retraction (rows)
    return W2, B2


def choose_aux(M, spec, models, exclude, seed=20261220):
    kind, n = spec.split(":")
    n = int(n)
    on_mesh = {canon(k) for k in M.k}
    trs = lambda k: min(k, canon(-np.array(k)))
    cand = sorted({trs(k) for k in M.cache if k not in on_mesh and k not in exclude and trs(k) not in exclude})
    cand = [np.array(k) for k in cand]
    if kind == "random":
        rng = np.random.default_rng(seed)
        return [cand[i] for i in rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
    # disagreement between existing candidate models (internal: no AO used for the choice)
    lo, hi = M.win
    spec_m = []
    for d in models:
        _, R, deg, H = read_wannier_hr(os.path.join(d, "wannier90_hr.dat"))
        spec_m.append(eval_hr_bloch(R.astype(float), deg, H, np.array(cand), return_vectors=False))
    score = np.zeros(len(cand))
    for a in range(len(models)):
        for b in range(a + 1, len(models)):
            for qi in range(len(cand)):
                ea, eb = spec_m[a][qi], spec_m[b][qi]
                ea, eb = ea[(ea >= lo) & (ea <= hi)], eb[(eb >= lo) & (eb <= hi)]
                mi, mj = match_1to1_order_preserving(np.sort(ea), np.sort(eb))
                rms = np.sqrt(np.mean((np.sort(ea)[mi] - np.sort(eb)[mj]) ** 2)) if len(mi) else 0.0
                score[qi] += rms * 1e3 + 5.0 * abs(len(ea) - len(eb))
    return [cand[i] for i in np.argsort(score)[::-1][:n]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--aux", default="random:16")
    ap.add_argument("--models", default="")
    ap.add_argument("--exclude-json", default="", help="eval_offgrid.json whose k-points must never be used")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--lam-count", type=float, default=1e-3)
    ap.add_argument("--lam-build", type=float, default=1e-3)
    ap.add_argument("--mu-range", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    M = Model(a.model_dir, a.cache_dir)
    excl = set()
    if a.exclude_json:
        ev = json.load(open(a.exclude_json))
        for wst in ev["metrics"].get("worst_states", []) + ev["metrics"].get("spurious_details", []):
            excl.add(canon(wst["k_frac"]))
    qs = choose_aux(M, a.aux, [x for x in a.models.split(",") if x], excl)
    aux = {"k": np.array(qs), "E": [M.cache[canon(q)] for q in qs]}
    phi = M.phi(aux["k"])
    Ws, Bs = list(M.W), list(M.B)
    L, parts, gW, gB = loss_grad(M, Ws, Bs, aux, phi, a.lam_count, a.lam_build, a.mu_range)
    hist = [dict(it=0, L=L, parts=parts)]
    alpha = 1.0
    for it in range(1, a.iters + 1):
        gn = np.sqrt(sum(np.sum(np.abs(x) ** 2) for x in gW) + sum(np.sum(np.abs(x) ** 2) for x in gB))
        ok = False
        for _ in range(12):
            W2, B2 = step(M, Ws, Bs, gW, gB, alpha)
            L2, p2, _, _ = loss_grad(M, W2, B2, aux, phi, a.lam_count, a.lam_build, a.mu_range, want_grad=False)
            if L2 <= L - 1e-4 * alpha * gn * gn:
                ok = True
                break
            alpha *= 0.5
        if not ok:
            break
        Ws, Bs = W2, B2
        L, parts, gW, gB = loss_grad(M, Ws, Bs, aux, phi, a.lam_count, a.lam_build, a.mu_range)
        alpha = min(alpha * 2.0, 64.0)
        if it % 10 == 0:
            hist.append(dict(it=it, L=L, parts=parts, alpha=alpha))
    os.makedirs(a.out, exist_ok=True)
    HR = M.HR(M.Hk_all(Ws, Bs))
    write_hr_from_blocks(__import__("pathlib").Path(a.out) / "wannier90_hr.dat", [tuple(int(round(x)) for x in r) for r in M.R],
                         [int(round(x)) for x in M.deg], HR, comment="AutoWannier interp_polish")
    for f in ("report.json", "scdm_config.json", "reference.json", "metrics.json", "wannier90_centres.xyz", "wannier90_tb.dat"):
        if os.path.isfile(os.path.join(a.model_dir, f)):
            shutil.copy(os.path.join(a.model_dir, f), os.path.join(a.out, f))
    info = dict(model=a.model_dir, aux=a.aux, n_aux=len(qs), aux_k=[list(map(float, q)) for q in qs], iters=a.iters,
                lam_count=a.lam_count, lam_build=a.lam_build, mu_range=a.mu_range, recon_err=M.recon_err, hr_err=M.hr_err,
                hist=hist, seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(a.out, "interp_polish.json"), "w"), indent=1, default=float)
    print(json.dumps({k: info[k] for k in ("aux", "n_aux", "recon_err", "hr_err", "seconds")}), "L0", hist[0]["parts"], "L_end", parts)


if __name__ == "__main__":
    main()
