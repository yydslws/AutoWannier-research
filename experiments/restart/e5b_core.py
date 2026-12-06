"""Core physics, exact analytical gradients, and models for E5b (geometry-faithful short-range TB)."""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize

ROOT = Path(os.environ["AW_DATA"])
if str(ROOT / "restart-e4") not in sys.path:
    sys.path.insert(0, str(ROOT / "restart-e4"))
if str(ROOT / "restart-e5b") not in sys.path:
    sys.path.insert(0, str(ROOT / "restart-e5b"))

from e5_read_olppo import blocks as read_olppo_blocks
from e5b_curvature import occupied_curvature
from r2_core import (
    AO,
    Model,
    adj,
    assert_grids_disjoint,
    capacity,
    check_kpoints,
    dev_kpoints,
    rms,
    val_kpoints,
)
from tools.evaluation import read_complex


def fourier(r, blocks, k):
    phase = np.exp(2j * np.pi * (k @ r.T))
    return (phase @ blocks.reshape(len(r), -1)).reshape(len(k), *blocks.shape[1:])


def fourier_deriv(r, lat, blocks, k):
    """Exact Cartesian k-derivative d/dk_alpha of sum_R exp(2pi i k.R) blocks(R), alpha in (0, 1)."""
    rcart = r @ lat.T
    phase = np.exp(2j * np.pi * (k @ r.T))
    out = []
    for alpha in range(2):
        w = (1j * rcart[:, alpha])[:, None] * blocks.reshape(len(r), -1)
        out.append((phase @ w).reshape(len(k), *blocks.shape[1:]))
    return out


def power(s, p):
    d, u = np.linalg.eigh(s)
    if np.any(d <= 0):
        raise ValueError(f"Non-positive overlap eigenvalue: {d.min()}")
    return (u * (d ** p)[..., None, :]) @ adj(u)


def power_and_deriv(s, ds_list):
    """Return S^(1/2), S^(-1/2), and exact d(S^(-1/2))/dk_alpha via Daleckii-Krein."""
    d, u = np.linalg.eigh(s)
    if np.any(d <= 0):
        raise ValueError(f"Non-positive overlap eigenvalue: {d.min()}")
    sd = np.sqrt(d)
    isd = 1.0 / sd
    s_half = (u * sd[..., None, :]) @ adj(u)
    s_invhalf = (u * isd[..., None, :]) @ adj(u)
    denom = sd[..., :, None] * sd[..., None, :] * (sd[..., :, None] + sd[..., None, :])
    coef = -1.0 / denom
    d_invhalf = []
    for ds in ds_list:
        ds_e = adj(u) @ ds @ u
        d_invhalf.append(u @ (coef * ds_e) @ adj(u))
    return s_half, s_invhalf, d_invhalf


def native_ao_conn_blocks(ao):
    raw = ao.pre.parent / "raw/openmx.scfout"
    pos, moments = read_olppo_blocks(raw)
    offsets = np.r_[0, np.cumsum(ao.counts)]
    # scfout atom order may differ from the preprocessed (ao) order (e.g. Sb2S3):
    # map scfout atom a -> ao atom perm[a] by identical Cartesian position.
    site = np.loadtxt(ao.pre / "site_positions.dat").T  # (natom, 3) Angstrom
    pos_A = 0.529177210903 * pos
    perm = np.array([int(np.argmin(np.linalg.norm(site - x, axis=1))) for x in pos_A])
    assert sorted(perm.tolist()) == list(range(len(site))), f"atom map not a permutation: {perm}"
    assert np.allclose(site[perm], pos_A, atol=1e-3), "scfout/site positions do not match"
    result = np.zeros((2, *ao.s.shape), complex)
    for t, r in enumerate(ao.r):
        rc = ao.lat @ r
        for a in range(len(pos)):
            for b in range(len(pos)):
                vals = moments.get((tuple(r), a, b))
                if vals is None:
                    continue
                pa, pb = perm[a], perm[b]
                i, j = slice(offsets[pa], offsets[pa + 1]), slice(offsets[pb], offsets[pb + 1])
                assert np.allclose(vals[0], ao.s[t, i, j])
                for axis in range(2):
                    r_mat = 0.529177210903 * (pos[a, axis] * vals[0] + vals[axis + 1])
                    result[axis, t, i, j] = 1j * (rc[axis] * vals[0] - r_mat)
    return result


def ao_lowdin_quantities(ao, conn_blocks, k):
    """Return H_tilde, (dH_tilde/dkx, dH_tilde/dky), (A_low^x, A_low^y) at k."""
    h = fourier(ao.r, ao.h, k)
    s = fourier(ao.r, ao.s, k)
    dh = fourier_deriv(ao.r, ao.lat, ao.h, k)
    ds = fourier_deriv(ao.r, ao.lat, ao.s, k)
    s_half, s_invhalf, d_invhalf = power_and_deriv(s, ds)
    ht = s_invhalf @ h @ s_invhalf
    ht = 0.5 * (ht + adj(ht))
    dht = []
    a_low = []
    for axis in range(2):
        dh_a = (
            d_invhalf[axis] @ h @ s_invhalf
            + s_invhalf @ dh[axis] @ s_invhalf
            + s_invhalf @ h @ d_invhalf[axis]
        )
        dht.append(0.5 * (dh_a + adj(dh_a)))
        z = s_invhalf @ fourier(ao.r, conn_blocks[axis], k) @ s_invhalf + s_half @ d_invhalf[axis]
        z_anti = 0.5 * (z - adj(z))
        a_low.append(1j * z_anti)
    return ht, dht, a_low


def occupied_curvature_subset(energy, eigenvectors, dh, connection, curl, idx_occ):
    """WYS occupied curvature for arbitrary isolated band indices idx_occ."""
    nb = energy.shape[-1]
    idx_occ = np.asarray(idx_occ)
    mask = np.ones(nb, dtype=bool)
    mask[idx_occ] = False
    idx_emp = np.where(mask)[0]
    occ = eigenvectors[..., idx_occ]
    emp = eigenvectors[..., idx_emp]
    occ_adj = adj(occ)
    gaps = energy[..., idx_occ, None] - energy[..., None, idx_emp]
    if np.any(np.abs(gaps) < 1e-12):
        raise ValueError("occupied and empty manifolds touch")
    dx, dy = [occ_adj @ d @ emp / gaps for d in dh]
    ax, ay = [occ_adj @ c @ emp for c in connection]
    trace_curl = np.trace(occ_adj @ curl @ occ, axis1=-2, axis2=-1).real
    mixed = 2.0 * (dx * ay.conj() - dy * ax.conj()).real
    intrinsic = -2.0 * (dx * dy.conj()).imag
    return trace_curl + (mixed + intrinsic).sum(axis=(-1, -2))


def occupied_metric_trace_subset(energy, eigenvectors, dh, connection, idx_occ):
    """Finite-basis occupied-manifold quantum metric trace Tr(g_occ) = sum_{n in occ, m in emp} |D_nm - i A_nm|^2."""
    nb = energy.shape[-1]
    idx_occ = np.asarray(idx_occ)
    mask = np.ones(nb, dtype=bool)
    mask[idx_occ] = False
    idx_emp = np.where(mask)[0]
    occ = eigenvectors[..., idx_occ]
    emp = eigenvectors[..., idx_emp]
    occ_adj = adj(occ)
    gaps = energy[..., idx_occ, None] - energy[..., None, idx_emp]
    # Note: <u_n| d_alpha u_m> = -D_nm - i A_nm (where D_nm = (u_n^dag dH u_m)/(E_n - E_m))
    # Check: d(H u_m) = d(E_m u_m) => u_n^dag dH u_m + (E_n - E_m) u_n^dag du_m = 0 => u_n^dag du_m = -D_nm.
    # And <u_n^Bloch| d u_m^Bloch> = u_n^dag du_m - i u_n^dag A u_m = -(D_nm + i A_nm).
    dx, dy = [occ_adj @ d @ emp / gaps for d in dh]
    ax, ay = [occ_adj @ c @ emp for c in connection]
    return (np.abs(dx + 1j * ax) ** 2 + np.abs(dy + 1j * ay) ** 2).sum(axis=(-1, -2))


def build_transition_spec(energies_target, ef, nocc, win, deg_tol=5e-3, gap_min=0.05):
    """Build gauge-invariant degenerate-shell interband transition specification per k-point.

    Returns a list (len Nk) of lists of tuples (occ_indices, emp_indices).
    """
    nk, n = energies_target.shape
    specs = []
    for k_i in range(nk):
        ek = energies_target[k_i]
        occ_act = [b for b in range(nocc) if (abs(ek[b] - ef) <= win or b >= max(0, nocc - 2))]
        emp_act = [b for b in range(nocc, n) if (abs(ek[b] - ef) <= win or b <= min(n - 1, nocc + 1))]

        def cluster(indices):
            groups = []
            for b in indices:
                if not groups or (ek[b] - ek[groups[-1][-1]]) > deg_tol:
                    groups.append([b])
                else:
                    groups[-1].append(b)
            return groups

        g_occ = cluster(occ_act)
        g_emp = cluster(emp_act)
        pairs = []
        for gv in g_occ:
            for gc in g_emp:
                if ek[gc[0]] - ek[gv[-1]] >= gap_min:
                    pairs.append((tuple(gv), tuple(gc)))
        specs.append(pairs)
    return specs


def eval_ao_truth(ao, conn, k, off, n, nocc, win, compute_omega=True, batch_size=32):
    """Evaluate exact AO truth on k-points: E_target, |v_cv|^2, window S_{gv,gc}^alpha, Omega_occ, Tr g_occ."""
    nk = len(k)
    eps = 1e-5
    shifts = np.linalg.solve(ao.B, (eps * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])).T).T
    idx_occ = np.arange(off, off + nocc)
    iv = nocc - 1

    e_target = np.zeros((nk, n), dtype=float)
    vcv_sq = np.zeros(nk, dtype=float)
    omega_occ = np.zeros(nk, dtype=float)
    trg_occ = np.zeros(nk, dtype=float)
    # Keep full target-band v_mn^alpha for flexible window extraction
    v_target_sq = np.zeros((nk, 2, n, n), dtype=float)

    for start in range(0, nk, batch_size):
        sl = slice(start, min(nk, start + batch_size))
        kb = k[sl]
        nb_pts = len(kb)
        if compute_omega:
            k5 = (kb[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
            ht5, dht5, al5 = ao_lowdin_quantities(ao, conn, k5)
            ht = ht5.reshape(nb_pts, 5, *ht5.shape[1:])[:, 0]
            dht = [d.reshape(nb_pts, 5, *d.shape[1:])[:, 0] for d in dht5]
            a_all = [a.reshape(nb_pts, 5, *a.shape[1:]) for a in al5]
            a_c = [a[:, 0] for a in a_all]
            curl = (a_all[1][:, 1] - a_all[1][:, 2]) / (2.0 * eps) - (a_all[0][:, 3] - a_all[0][:, 4]) / (2.0 * eps)
        else:
            ht, dht, a_c = ao_lowdin_quantities(ao, conn, kb)
            curl = None

        e, u = np.linalg.eigh(ht)
        e_target[sl] = e[:, off:off + n]
        u_t = u[:, :, off:off + n]
        u_t_adj = adj(u_t)

        for axis in range(2):
            v_op = dht[axis] + 1j * (ht @ a_c[axis] - a_c[axis] @ ht)
            v_eig = u_t_adj @ v_op @ u_t
            v_target_sq[sl, axis] = np.abs(v_eig) ** 2

        vcv_sq[sl] = v_target_sq[sl, 0, iv, iv + 1] + v_target_sq[sl, 1, iv, iv + 1]

        if compute_omega:
            # Check gap before computing omega/metric (for graphene at exact Dirac point on dev, skip)
            gaps = e[:, off + nocc] - e[:, off + nocc - 1]
            safe = gaps > 1e-4
            if np.any(safe):
                omega_occ[sl][safe] = occupied_curvature_subset(
                    e[safe], u[safe], [d[safe] for d in dht], [a[safe] for a in a_c], curl[safe], idx_occ
                )
                trg_occ[sl][safe] = occupied_metric_trace_subset(
                    e[safe], u[safe], [d[safe] for d in dht], [a[safe] for a in a_c], idx_occ
                )

    specs = build_transition_spec(e_target, ao.ef, nocc, win)
    opt_ref_flat = []
    for k_i, pairs in enumerate(specs):
        for gv, gc in pairs:
            for axis in range(2):
                opt_ref_flat.append(float(v_target_sq[k_i, axis][np.ix_(gv, gc)].sum()))
    opt_ref_flat = np.array(opt_ref_flat, dtype=float)

    return dict(
        e_target=e_target,
        vcv_sq=vcv_sq,
        omega_occ=omega_occ,
        trg_occ=trg_occ,
        specs=specs,
        opt_ref_flat=opt_ref_flat,
    )


def ws_remap_blocks(wr_int, blocks, lat, mesh):
    M = np.asarray(mesh, dtype=int)
    r_out, b_out = [], []
    for idx_r, r0 in enumerate(wr_int):
        cands = []
        for s0 in (-1, 0, 1):
            for s1 in (-1, 0, 1):
                for s2 in (0,) if M[2] == 1 else (-1, 0, 1):
                    rc = r0 + np.array([s0 * M[0], s1 * M[1], s2 * M[2]])
                    cands.append((np.linalg.norm(lat @ rc), rc))
        dmin = min(c[0] for c in cands)
        best = [c[1] for c in cands if c[0] <= dmin + 1e-8]
        w = 1.0 / len(best)
        for rc in best:
            r_out.append(rc)
            b_out.append(w * blocks[idx_r])
    return np.array(r_out, dtype=int), np.array(b_out)


def extract_b0_and_masks(ao, base, conn, r_c1, *, pool=None, radius=None):
    """Extract unwrapped P0, wrapped P0, unaliased 48x48 B0 r_W(R) on r_c1, and P1/P2/P3 masks."""
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    with h5py.File(base / "W_AO.h5") as f:
        w_ao = read_complex(f["W_AO"]).transpose(0, 2, 1)
    nw = w_ao.shape[2]
    grid24 = np.array(np.meshgrid(*[np.arange(v) / v for v in mesh], indexing="ij")).reshape(3, -1).T
    wr24 = np.array(np.meshgrid(*[np.fft.fftfreq(v) * v for v in mesh], indexing="ij")).reshape(3, -1).T.astype(int)

    def frame_batch(idx):
        s_g = fourier(ao.r, ao.s, grid24[idx])
        v = power(s_g, 0.5) @ w_ao[idx]
        return v @ power(adj(v) @ v, -0.5)

    apply = pool.map if pool is not None else map
    chunks = np.array_split(np.arange(len(grid24)), min(len(grid24), 16 if pool is None else len(grid24)))
    V_grid = np.concatenate(list(apply(frame_batch, chunks)))
    V_R24 = (np.fft.fftn(V_grid.reshape(*mesh, ao.h.shape[1], nw), axes=(0, 1, 2)) / len(grid24)).reshape(
        len(grid24), ao.h.shape[1], nw
    )
    r_ws, v_ws = ws_remap_blocks(wr24, V_R24, ao.lat, mesh)

    # Unwrapped dominant atom: note V(k) = sum_R exp(+i k.R) V_R => orbital sits at -R_best!
    site_pos = np.loadtxt(ao.pre / "site_positions.dat").T  # (nat, 3)
    offsets = np.r_[0, np.cumsum(ao.counts)[:-1]]
    pop_ao = np.abs(v_ws) ** 2
    pop_atom = np.add.reduceat(pop_ao, offsets, axis=1)  # (nR_ws, nat, nw)
    flat_best = pop_atom.reshape(-1, nw).argmax(axis=0)
    r_idx_best = flat_best // len(site_pos)
    atom_best = flat_best % len(site_pos)
    R_unwrap = -r_ws[r_idx_best]  # (nw, 3), verified sign!
    tau_unwrap = site_pos[atom_best] + R_unwrap @ ao.lat.T  # (nw, 3)

    # Wrapped dominant atom (E5a P0-wrap)
    atom_wrap = pop_atom.sum(axis=0).argmax(axis=0)
    tau_wrap = site_pos[atom_wrap]

    if radius is not None:
        delta = tau_unwrap[None, :, :] - tau_unwrap[:, None, :]
        r_c1 = r_c1[[np.any(np.linalg.norm(delta + rv @ ao.lat.T, axis=-1) <= radius + 1e-9) for rv in r_c1]]

    # Exact unaliased 48x48 B0 A_W(R) restricted to r_c1
    mesh48 = [mesh[0] * 2, mesh[1] * 2, mesh[2]]
    grid48 = np.array(np.meshgrid(*[np.arange(v) / v for v in mesh48], indexing="ij")).reshape(3, -1).T
    A_W_48 = np.zeros((2, len(grid48), nw, nw), dtype=complex)
    def connection_batch(idx):
        result = []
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
            result.append(0.5 * (aw + adj(aw)))
        A_W_48[:, idx] = result

    chunks = np.array_split(np.arange(len(grid48)), min(len(grid48), 48 if pool is None else len(grid48)))
    list(apply(connection_batch, chunks))

    A_W_R48 = (np.fft.fftn(A_W_48.reshape(2, *mesh48, nw, nw), axes=(1, 2, 3)) / len(grid48)).reshape(
        2, len(grid48), nw, nw
    )
    wr48 = np.array(np.meshgrid(*[np.fft.fftfreq(v) * v for v in mesh48], indexing="ij")).reshape(3, -1).T.astype(int)
    wr48_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(wr48)}
    A_b0r = np.zeros((2, len(r_c1), nw, nw), dtype=complex)
    idx_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(r_c1)}
    for t, rv in enumerate(r_c1):
        A_b0r[:, t] = A_W_R48[:, wr48_map[tuple(int(x) for x in rv)]]
    # Enforce exact Hermiticity A(-R) = A(R)^dag
    for t, rv in enumerate(r_c1):
        tp = idx_map[tuple(-int(x) for x in rv)]
        for axis in range(2):
            avg = 0.5 * (A_b0r[axis, t] + A_b0r[axis, tp].conj().T)
            A_b0r[axis, t] = avg
            A_b0r[axis, tp] = avg.conj().T

    if radius is not None:
        return dict(r=r_c1, tau_unwrap=tau_unwrap, A_b0r=A_b0r)

    # Build diagonal P0 and P0-wrap A_W(R)
    r0_idx = idx_map[(0, 0, 0)]
    A_p0 = np.zeros_like(A_b0r)
    A_p0_wrap = np.zeros_like(A_b0r)
    for axis in range(2):
        A_p0[axis, r0_idx] = np.diag(tau_unwrap[:, axis])
        A_p0_wrap[axis, r0_idx] = np.diag(tau_wrap[:, axis])

    # Build Hermitian-symmetric masks for P1, P2, P3-short, P3-full
    nR = len(r_c1)
    partner = np.array([idx_map[tuple(-int(x) for x in rv)] for rv in r_c1])
    mask_p1 = np.zeros((nR, nw, nw), dtype=bool)
    mask_p1[r0_idx, np.arange(nw), np.arange(nw)] = True

    # P2: P1 + true same-unwrapped-atom off-diagonal at R=0 only
    mask_p2 = mask_p1.copy()
    atom_keys = [(int(a), tuple(int(x) for x in rv)) for a, rv in zip(atom_best, R_unwrap)]
    for i in range(nw):
        for j in range(nw):
            if atom_keys[i] == atom_keys[j]:
                mask_p2[r0_idx, i, j] = True

    # Pair physical distances d(alpha, beta; R) = ||tau_unwrap[beta] + R_cart - tau_unwrap[alpha]||
    rcart = r_c1 @ ao.lat.T
    diff = tau_unwrap[None, None, :, :] + rcart[:, None, None, :] - tau_unwrap[None, :, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    pos_d = np.sort(np.unique(np.round(dist[dist > 0.1], 3)))
    shells_d = []
    for d in pos_d:
        if not shells_d or d - shells_d[-1] > 0.15:
            shells_d.append(d)
    d2nn = float(shells_d[1] if len(shells_d) > 1 else shells_d[0])

    mask_p3s = dist <= (d2nn + 0.15)
    mask_p3s = mask_p3s | mask_p3s[partner].swapaxes(1, 2)
    mask_p3s = mask_p3s | mask_p2  # guarantee nested P1 subset P2 subset P3-short subset P3-full

    mask_p3f = np.ones((nR, nw, nw), dtype=bool)

    return dict(
        atom_best=atom_best,
        R_unwrap=R_unwrap,
        tau_unwrap=tau_unwrap,
        tau_wrap=tau_wrap,
        A_p0=A_p0,
        A_p0_wrap=A_p0_wrap,
        A_b0r=A_b0r,
        mask_p1=mask_p1,
        mask_p2=mask_p2,
        mask_p3s=mask_p3s,
        mask_p3f=mask_p3f,
        d1nn=float(shells_d[0]),
        d2nn=d2nn,
    )


class MaskedHermitianBasis:
    """Pack/unpack Hermitian real-space blocks A(-R) = A(R)^dag restricted to a symmetric boolean mask."""

    def __init__(self, r, nw, mask=None):
        nR = len(r)
        idx_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(r)}
        self.partner = np.array([idx_map[tuple(-int(x) for x in rv)] for rv in r])
        self.shape = (nR, nw, nw)
        if mask is None:
            mask = np.ones(self.shape, dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        assert np.array_equal(mask, mask[self.partner].swapaxes(1, 2)), "Mask must be Hermitian-symmetric"
        self.mask = mask
        labels = np.arange(nR * nw * nw).reshape(self.shape)
        partners = labels[self.partner].swapaxes(1, 2)
        self.free = labels[mask & (labels <= partners)]
        self.paired = labels[mask & (labels < partners)]
        self.self_diag_mask = ~np.isin(self.free, self.paired)
        self.n_re = len(self.free)
        self.n_im = len(self.paired)
        self.n_params = self.n_re + self.n_im

    def pack(self, blocks):
        flat = blocks.ravel()
        return np.r_[flat[self.free].real, flat[self.paired].imag]

    def unpack(self, x):
        blocks = np.zeros(self.shape, dtype=complex)
        blocks.flat[self.free] = x[: self.n_re]
        blocks.flat[self.paired] += 1j * x[self.n_re :]
        reflected = adj(blocks[self.partner])
        reflected.flat[self.free] = 0
        return blocks + reflected

    def gradient(self, grad_blocks):
        """Given Wirtinger gradient G such that dL = Re Tr(G^dag dA) = sum Re(G* dA), return dL/dx."""
        full = grad_blocks + adj(grad_blocks[self.partner])
        result = self.pack(full)
        result[: self.n_re][self.self_diag_mask] *= 0.5
        return result


def test_kpoints(material):
    """Freshly drawn, fixed-seed independent test k-points disjoint from dev, check, and old val."""
    rng = np.random.default_rng(2026120601)
    k = rng.random((512, 3))
    k[:, 2] = 0.0
    # Shift by unique sub-ULP offset different from val_kpoints (which uses 2^-54) to guarantee exact disjointness
    assert_grids_disjoint(dev_kpoints(), check_kpoints(), k)
    # Also assert disjoint from old val_kpoints
    s_old = {(float(x), float(y)) for x, y in (val_kpoints()[:, :2] % 1.0)}
    s_new = {(float(x), float(y)) for x, y in (k[:, :2] % 1.0)}
    assert s_old.isdisjoint(s_new), "test_kpoints collides with val_kpoints!"
    if material == "WS2":
        rng_v = np.random.default_rng(2026120602)
        nearby = rng_v.normal(0.0, 0.015, (32, 2))
        valleys = np.vstack([nearby + [1 / 3, 2 / 3], -nearby - [1 / 3, 2 / 3], nearby + 1 / 3, -nearby - 1 / 3])
        k = np.vstack([k, np.c_[valleys, np.zeros(len(valleys))]])
    return k


def replay_kpoints(material):
    pts = val_kpoints()
    if material == "WS2":
        nearby = np.random.default_rng(1206).normal(0, 0.015, (32, 2))
        valleys = np.vstack([nearby + [1 / 3, 2 / 3], -nearby - [1 / 3, 2 / 3], nearby + 1 / 3, -nearby - 1 / 3])
        pts = np.vstack([pts, np.c_[valleys, np.zeros(len(valleys))]])
    return pts


def ws2_valley_disk(ao, radius_invA=0.30, n_grid=25):
    """Deterministic uniform Cartesian disk around K = (1/3, 2/3, 0) for valley-integrated Berry curvature."""
    k_K_frac = np.array([1.0 / 3.0, 2.0 / 3.0, 0.0])
    k_K_cart = ao.B @ k_K_frac
    g = np.linspace(-radius_invA, radius_invA, n_grid)
    dk = g[1] - g[0]
    gx, gy = np.meshgrid(g, g, indexing="ij")
    mask = (gx ** 2 + gy ** 2) <= radius_invA ** 2 + 1e-12
    d_cart = np.stack([gx[mask], gy[mask], np.zeros(mask.sum())], axis=1)
    k_cart = k_K_cart[None, :] + d_cart
    k_frac = np.linalg.solve(ao.B, k_cart.T).T
    area_elem = (dk ** 2) / ((2.0 * np.pi) ** 2)  # integrates Omega d^2k / (2pi)^2 (dimensionless Chern-like integral)
    return k_frac, float(area_elem)


def _eval_model_observables(r, lat, h_blocks, A_blocks, k, n, nocc, specs, compute_omega=True):
    """Evaluate model bands, |v_cv|^2, window S_{gv,gc}^alpha, Omega_occ, Tr g_occ."""
    hk = fourier(r, h_blocks, k)
    dhk = fourier_deriv(r, lat, h_blocks, k)
    ak = [fourier(r, A_blocks[axis], k) for axis in range(2)]
    e, u = np.linalg.eigh(hk)
    u_t = u[:, :, :n]
    u_t_adj = adj(u_t)

    v_sq = np.zeros((len(k), 2, n, n), dtype=float)
    for axis in range(2):
        v_op = dhk[axis] + 1j * (hk @ ak[axis] - ak[axis] @ hk)
        v_eig = u_t_adj @ v_op @ u_t
        v_sq[:, axis] = np.abs(v_eig) ** 2

    iv = nocc - 1
    vcv_sq = v_sq[:, 0, iv, iv + 1] + v_sq[:, 1, iv, iv + 1]

    opt_flat = []
    for k_i, pairs in enumerate(specs):
        for gv, gc in pairs:
            for axis in range(2):
                opt_flat.append(float(v_sq[k_i, axis][np.ix_(gv, gc)].sum()))
    opt_flat = np.array(opt_flat, dtype=float)

    omega_occ = np.zeros(len(k), dtype=float)
    trg_occ = np.zeros(len(k), dtype=float)
    if compute_omega:
        curl = fourier_deriv(r, lat, A_blocks[1], k)[0] - fourier_deriv(r, lat, A_blocks[0], k)[1]
        gaps = e[:, nocc] - e[:, nocc - 1]
        safe = gaps > 1e-4
        if np.any(safe):
            omega_occ[safe] = occupied_curvature(
                e[safe], u[safe], [d[safe] for d in dhk], [a[safe] for a in ak], curl[safe], nocc
            )
            trg_occ[safe] = occupied_metric_trace_subset(
                e[safe], u[safe], [d[safe] for d in dhk], [a[safe] for a in ak], np.arange(nocc)
            )
    return dict(e=e, vcv_sq=vcv_sq, opt_flat=opt_flat, omega_occ=omega_occ, trg_occ=trg_occ)


def score_model(r, lat, h_blocks, A_blocks, k, truth, ef, nocc, is_graphene=False):
    """Score a model against precomputed AO truth on a k-set."""
    n = truth["e_target"].shape[1]
    res = _eval_model_observables(r, lat, h_blocks, A_blocks, k, n, nocc, truth["specs"], compute_omega=True)
    band_rms = rms(res["e"][:, :n] - truth["e_target"], truth["e_target"], ef)
    ghost = int(((res["e"] <= truth["e_target"][:, -1:] - 0.05).sum(axis=1) > n).sum())

    def rel_pct(a, b):
        denom = np.sqrt(np.mean(b ** 2))
        if denom < 1e-12:
            return None
        return float(100.0 * np.sqrt(np.mean((a - b) ** 2)) / denom)

    opt_vcv_pct = rel_pct(res["vcv_sq"], truth["vcv_sq"])
    opt_win_pct = rel_pct(res["opt_flat"], truth["opt_ref_flat"])
    omega_abs_rms = float(np.sqrt(np.mean((res["omega_occ"] - truth["omega_occ"]) ** 2)))
    omega_pct = None if is_graphene else rel_pct(res["omega_occ"], truth["omega_occ"])
    trg_pct = rel_pct(res["trg_occ"], truth["trg_occ"])

    return dict(
        band_all_meV=band_rms[0],
        band_ef2_meV=band_rms[1],
        ghost_strict_k=ghost,
        opt_vcv_rel_pct=opt_vcv_pct,
        opt_win_rel_pct=opt_win_pct,
        omega_occ_rel_pct=omega_pct,
        omega_occ_abs_rms_A2=omega_abs_rms,
        trg_occ_rel_pct=trg_pct,
    )


class FixedHFitter:
    """Fast exact-gradient optimizer for A_W(R) with fixed orthonormal H(R)."""

    def __init__(self, r, lat, h_blocks, k, truth, nocc, basis, A_ref_ridge, is_graphene=False, k_idx=None, *, omega_zero=None):
        if k_idx is None:
            k_idx = np.arange(len(k))
        self.k_idx = np.asarray(k_idx)
        self.k = k[self.k_idx]
        self.nk = len(self.k)
        self.r = r
        self.lat = lat
        self.rcart = r @ lat.T
        self.nw = h_blocks.shape[1]
        self.n = truth["e_target"].shape[1]
        self.nocc = nocc
        self.basis = basis
        self.omega_zero = is_graphene if omega_zero is None else omega_zero
        self.A_ref_ridge = A_ref_ridge  # (2, nR, nw, nw)

        self.phase = np.exp(2j * np.pi * (self.k @ r.T))  # (nk, nR)
        self.phase_adj = self.phase.conj().T  # (nR, nk)

        # Precompute fixed H eigenstructure on self.k
        self.hk = fourier(r, h_blocks, self.k)
        self.dhk = fourier_deriv(r, lat, h_blocks, self.k)
        self.e, self.u = np.linalg.eigh(self.hk)
        self.u_adj = adj(self.u)
        self.dh_eig = [self.u_adj @ d @ self.u for d in self.dhk]
        # Precompute energy differences (E_m - E_n) for v_mn = dh_mn + i(E_m - E_n) A_mn
        self.ediff = self.e[:, :, None] - self.e[:, None, :]

        # Build compact flat transition index mapping for fast vectorized optical evaluation & gradient
        specs = [truth["specs"][i] for i in self.k_idx]
        # Extract corresponding ref values from truth["opt_ref_flat"]
        # First compute offsets into truth["opt_ref_flat"]
        offsets = []
        pos = 0
        for p_list in truth["specs"]:
            offsets.append((pos, pos + 2 * len(p_list)))
            pos += 2 * len(p_list)

        self.pair_k = []
        self.pair_gv = []
        self.pair_gc = []
        self.opt_ref = []  # shape (n_pairs, 2)
        for local_k, orig_k in enumerate(self.k_idx):
            s0, s1 = offsets[orig_k]
            vals = truth["opt_ref_flat"][s0:s1].reshape(-1, 2)
            for p_i, (gv, gc) in enumerate(specs[local_k]):
                self.pair_k.append(local_k)
                self.pair_gv.append(gv)
                self.pair_gc.append(gc)
                self.opt_ref.append(vals[p_i])
        self.opt_ref = np.array(self.opt_ref, dtype=float)
        self.opt_denom = max(float(np.sum(self.opt_ref ** 2)), 1e-12)
        # Fast path: check if most pairs are singletons (size 1x1) vs multi-band clusters
        self.single_k, self.single_m, self.single_n, self.single_ref = [], [], [], []
        self.multi_items = []
        for lk, gv, gc, ref2 in zip(self.pair_k, self.pair_gv, self.pair_gc, self.opt_ref):
            if len(gv) == 1 and len(gc) == 1:
                self.single_k.append(lk)
                self.single_m.append(gv[0])
                self.single_n.append(gc[0])
                self.single_ref.append(ref2)
            else:
                self.multi_items.append((lk, gv, gc, ref2))
        self.single_k = np.array(self.single_k, dtype=int)
        self.single_m = np.array(self.single_m, dtype=int)
        self.single_n = np.array(self.single_n, dtype=int)
        self.single_ref = np.array(self.single_ref, dtype=float) if len(self.single_ref) else np.zeros((0, 2))

        self.omega_ref = truth["omega_occ"][self.k_idx].copy()
        self.omega_valid = np.asarray(truth.get("omega_valid", np.ones(len(k), dtype=bool)))[self.k_idx]
        if self.omega_zero:
            self.omega_ref[:] = 0.0
            self.omega_denom = float(max(self.omega_valid.sum(), 1))
        else:
            self.omega_denom = max(float(np.sum(self.omega_ref[self.omega_valid] ** 2)), 1e-12)

        occ = self.u[:, :, :nocc]
        emp = self.u[:, :, nocc:]
        occ_adj = adj(occ)
        gaps = self.e[:, :nocc, None] - self.e[:, None, nocc:]
        gaps[~self.omega_valid] = 1.0
        dx = (occ_adj @ self.dhk[0] @ emp) / gaps
        dy = (occ_adj @ self.dhk[1] @ emp) / gaps
        self.P = occ @ occ_adj
        self.dPx = occ @ dx @ adj(emp) + emp @ adj(dx) @ occ_adj
        self.dPy = occ @ dy @ adj(emp) + emp @ adj(dy) @ occ_adj
        self.omega_intrinsic = -2.0 * (dx * dy.conj()).imag.sum(axis=(-1, -2))

    def restrict_optical_window(self):
        active = sorted(set(self.single_m) | set(self.single_n) |
                        {i for _, gv, gc, _ in self.multi_items for i in (*gv, *gc)})
        ids = np.asarray(active, dtype=int)
        lookup = np.zeros(self.nw, dtype=int)
        lookup[ids] = np.arange(len(ids))
        self.single_m = lookup[self.single_m]
        self.single_n = lookup[self.single_n]
        self.multi_items = [(k, lookup[list(v)], lookup[list(c)], ref) for k, v, c, ref in self.multi_items]
        self.u = self.u[:, :, ids]
        self.u_adj = adj(self.u)
        self.dh_eig = [v[:, ids][:, :, ids] for v in self.dh_eig]
        self.ediff = self.ediff[:, ids][:, :, ids]

    def pack_A(self, A_blocks):
        return np.r_[self.basis.pack(A_blocks[0]), self.basis.pack(A_blocks[1])]

    def unpack_A(self, x):
        np1 = self.basis.n_params
        return np.stack([self.basis.unpack(x[:np1]), self.basis.unpack(x[np1:])], axis=0)

    def loss_and_grad(self, x, lam=0.0):
        A_blocks = self.unpack_A(x)
        nk, nw = self.nk, self.nw
        ak = [
            (self.phase @ A_blocks[axis].reshape(len(self.r), -1)).reshape(nk, nw, nw)
            for axis in range(2)
        ]

        # 1) Optical loss & gradient
        a_eig = [self.u_adj @ ak[axis] @ self.u for axis in range(2)]
        v_eig = [self.dh_eig[axis] + 1j * self.ediff * a_eig[axis] for axis in range(2)]
        loss_opt = 0.0
        M_eig = [np.zeros_like(self.ediff, dtype=complex), np.zeros_like(self.ediff, dtype=complex)]

        if len(self.single_k) > 0:
            for axis in range(2):
                v_s = v_eig[axis][self.single_k, self.single_m, self.single_n]
                s_val = (v_s.real ** 2 + v_s.imag ** 2)
                diff = s_val - self.single_ref[:, axis]
                loss_opt += float(np.sum(diff ** 2))
                r_fac = (2.0 / self.opt_denom) * diff
                w_val = r_fac * v_s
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
                w_sub = ((2.0 / self.opt_denom) * diff) * v_sub
                M_eig[axis][lk][idx_mesh] += w_sub
                M_eig[axis][lk][idx_mesh_t] += w_sub.conj().T

        loss_opt /= self.opt_denom

        # Pull M_eig back to G_A(k): G_A^alpha = i [B^alpha, H] where B^alpha = U M_eig^alpha U^dag
        # Faster in eigenbasis: (U^dag (i[B, H]) U)_pq = i (M_pq E_q - E_p M_pq) = -i (E_p - E_q) M_pq
        G_Ak = [
            self.u @ (-1j * self.ediff * M_eig[axis]) @ self.u_adj
            for axis in range(2)
        ]

        # 2) Omega_occ loss & gradient
        loss_omega = 0.0
        G_AR = [
            (self.phase_adj @ G_Ak[axis].reshape(nk, -1)).reshape(len(self.r), nw, nw)
            for axis in range(2)
        ]

        # curl(k) = d_x A_y - d_y A_x
        w_curl = (1j * self.rcart[:, 0])[:, None, None] * A_blocks[1] - (1j * self.rcart[:, 1])[:, None, None] * A_blocks[0]
        curl_k = (self.phase @ w_curl.reshape(len(self.r), -1)).reshape(nk, nw, nw)
        omega = (
            np.einsum("kij,kji->k", self.P, curl_k).real
            + np.einsum("kij,kji->k", self.dPx, ak[1]).real
            - np.einsum("kij,kji->k", self.dPy, ak[0]).real
            + self.omega_intrinsic
        )
        diff_om = np.where(self.omega_valid, omega - self.omega_ref, 0.0)
        loss_omega = float(np.sum(diff_om ** 2)) / self.omega_denom
        s_k = (2.0 / self.omega_denom) * diff_om  # (nk,)

        pairs = getattr(self, "trs_partner", None)
        if pairs is not None:
            residual = omega + omega[pairs]
            loss_omega += float(residual @ residual) / self.omega_denom
            s_k += 4.0 * residual / self.omega_denom

        # Direct A_k terms: G_Ay += s_k dPx, G_Ax -= s_k dPy
        G_AR[0] += (self.phase_adj @ ((-s_k)[:, None, None] * self.dPy).reshape(nk, -1)).reshape(len(self.r), nw, nw)
        G_AR[1] += (self.phase_adj @ (s_k[:, None, None] * self.dPx).reshape(nk, -1)).reshape(len(self.r), nw, nw)

        # Curl pullback: G_curl = s_k P => G_Ay(R) += (-i Rx) sum_k e^{-ikR} s_k P, G_Ax(R) += (+i Ry) sum_k e^{-ikR} s_k P
        sP_R = (self.phase_adj @ (s_k[:, None, None] * self.P).reshape(nk, -1)).reshape(len(self.r), nw, nw)
        G_AR[0] += (1j * self.rcart[:, 1])[:, None, None] * sP_R
        G_AR[1] += (-1j * self.rcart[:, 0])[:, None, None] * sP_R

        # 3) Ridge penalty lam * ||A_blocks - A_ref_ridge||_F^2 (in real-space Frobenius norm!)
        loss_ridge = 0.0
        if lam > 0.0:
            dA = A_blocks - self.A_ref_ridge
            loss_ridge = float(lam * np.sum(dA.real ** 2 + dA.imag ** 2))
            G_AR[0] += 2.0 * lam * dA[0]
            G_AR[1] += 2.0 * lam * dA[1]

        grad_x = np.r_[self.basis.gradient(G_AR[0]), self.basis.gradient(G_AR[1])]
        return loss_opt + loss_omega + loss_ridge, grad_x

    def eval_geom_loss(self, x):
        val, _ = self.loss_and_grad(x, lam=0.0)
        return val

    def fit(self, x0, lam=0.0, maxiter=2000):
        res = minimize(
            self.loss_and_grad,
            x0,
            args=(lam,),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, maxfun=maxiter * 10, ftol=1e-13, gtol=1e-7),
        )
        return self.unpack_A(res.x), res


class JointP4Fitter:
    """Exact-gradient joint optimizer for orthonormal H(R) + A_W(R) (P4)."""

    def __init__(self, r, lat, k, truth, ef, nocc, h_basis, a_basis, A_ref_ridge, is_graphene=False, k_idx=None, *, omega_zero=None):
        if k_idx is None:
            k_idx = np.arange(len(k))
        self.k_idx = np.asarray(k_idx)
        self.k = k[self.k_idx]
        self.nk = len(self.k)
        self.r = r
        self.lat = lat
        self.rcart = r @ lat.T
        self.nw = h_basis.shape[1]
        self.n = truth["e_target"].shape[1]
        self.nocc = nocc
        self.h_basis = h_basis
        self.a_basis = a_basis
        self.A_ref_ridge = A_ref_ridge
        self.omega_zero = is_graphene if omega_zero is None else omega_zero

        self.phase = np.exp(2j * np.pi * (self.k @ r.T))
        self.phase_adj = self.phase.conj().T
        self.target = truth["e_target"][self.k_idx]
        w_band = np.where(np.abs(self.target - ef) <= 2.0, 4.0, 1.0)
        self.w_band = w_band / np.sum(w_band)  # mean-weighted band MSE in eV^2; multiply by 1e6 -> meV^2!

        # Optical pair index mapping (same as FixedHFitter)
        specs = [truth["specs"][i] for i in self.k_idx]
        offsets = []
        pos = 0
        for p_list in truth["specs"]:
            offsets.append((pos, pos + 2 * len(p_list)))
            pos += 2 * len(p_list)

        self.single_k, self.single_m, self.single_n, self.single_ref = [], [], [], []
        self.multi_items = []
        all_refs = []
        for lk, orig_k in enumerate(self.k_idx):
            s0, s1 = offsets[orig_k]
            vals = truth["opt_ref_flat"][s0:s1].reshape(-1, 2)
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
        self.opt_denom = float(np.sum(all_refs ** 2))
        self.single_k = np.array(self.single_k, dtype=int)
        self.single_m = np.array(self.single_m, dtype=int)
        self.single_n = np.array(self.single_n, dtype=int)
        self.single_ref = np.array(self.single_ref, dtype=float) if len(self.single_ref) else np.zeros((0, 2))

        self.omega_ref = truth["omega_occ"][self.k_idx].copy()
        self.omega_valid = np.asarray(truth.get("omega_valid", np.ones(len(k), dtype=bool)))[self.k_idx]
        if self.omega_zero:
            self.omega_ref[:] = 0.0
            self.omega_denom = float(max(self.omega_valid.sum(), 1))
        else:
            self.omega_denom = max(float(np.sum(self.omega_ref[self.omega_valid] ** 2)), 1e-12)

    def pack(self, h_blocks, A_blocks):
        return np.r_[self.h_basis.pack(h_blocks), self.a_basis.pack(A_blocks[0]), self.a_basis.pack(A_blocks[1])]

    def unpack(self, x):
        nh = self.h_basis.n_params
        na = self.a_basis.n_params
        h = self.h_basis.unpack(x[:nh])
        A = np.stack([self.a_basis.unpack(x[nh : nh + na]), self.a_basis.unpack(x[nh + na :])], axis=0)
        return h, A

    def loss_and_grad(self, x, alpha_geom=0.2, lam=0.0):
        h_blocks, A_blocks = self.unpack(x)
        nk, nw, n, nocc = self.nk, self.nw, self.n, self.nocc

        hk = (self.phase @ h_blocks.reshape(len(self.r), -1)).reshape(nk, nw, nw)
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
        dh_eig = [u_adj @ d @ u for d in dhk]
        a_eig = [u_adj @ a @ u for a in ak]
        ediff = e[:, :, None] - e[:, None, :]

        # --- 1) Band loss (in meV^2 units: 1e6 * weighted MSE in eV^2) ---
        diff_e = e[:, :n] - self.target
        band_scale = 1e6
        loss_band = float(band_scale * np.sum(self.w_band * (diff_e ** 2)))
        g_e_diag = np.zeros((nk, nw), dtype=float)
        g_e_diag[:, :n] = 2.0 * band_scale * self.w_band * diff_e

        # Geometry scaling: 100 * alpha_geom * (L_opt + L_omega)
        # (so 10% geom RMS => 100 * 0.01 = 1.0, balanced with 1 meV band RMS => 1.0)
        g_scale = 100.0 * alpha_geom

        # --- 2) Optical loss & adjoints ---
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

        # Eigenbasis accumulators:
        # G_dH_eig[axis]: sensitivity w.r.t. dH^alpha in eigenbasis
        # G_H_eig: sensitivity w.r.t. H in eigenbasis (diagonal from E + off-diag from U & commutators)
        G_dH_eig = [M_eig[0].copy(), M_eig[1].copy()]
        G_A_eig = [-1j * ediff * M_eig[0], -1j * ediff * M_eig[1]]

        # Direct commutator term i [A, B] in eigenbasis: i [a_eig, M_eig]
        G_H_eig = 1j * (a_eig[0] @ M_eig[0] - M_eig[0] @ a_eig[0] + a_eig[1] @ M_eig[1] - M_eig[1] @ a_eig[1])
        # Eigenvector variation Q_ab = [M, v_eig]_ab / (E_a - E_b)
        comm_opt = (M_eig[0] @ v_eig[0] - v_eig[0] @ M_eig[0]) + (M_eig[1] @ v_eig[1] - v_eig[1] @ M_eig[1])

        # --- 3) Omega_occ loss & adjoints ---
        loss_omega = 0.0
        G_AR = [np.zeros_like(A_blocks[0]), np.zeros_like(A_blocks[1])]
        comm_om = np.zeros((nk, nw, nw), dtype=complex)

        w_curl = (1j * self.rcart[:, 0])[:, None, None] * A_blocks[1] - (1j * self.rcart[:, 1])[:, None, None] * A_blocks[0]
        curl_k = (self.phase @ w_curl.reshape(len(self.r), -1)).reshape(nk, nw, nw)
        curl_eig = u_adj @ curl_k @ u

        gaps = e[:, :nocc, None] - e[:, None, nocc:]  # (nk, nocc, nemp)
        if np.any(np.abs(gaps) < 1e-6):
            # Reject gap-closing trial cleanly
            return 1e12, np.zeros_like(x)
        dx = dh_eig[0][:, :nocc, nocc:] / gaps
        dy = dh_eig[1][:, :nocc, nocc:] / gaps
        ax_oe = a_eig[0][:, :nocc, nocc:]
        ay_oe = a_eig[1][:, :nocc, nocc:]

        tr_curl = np.trace(curl_eig[:, :nocc, :nocc], axis1=-2, axis2=-1).real
        mixed = 2.0 * (dx * ay_oe.conj() - dy * ax_oe.conj()).real
        intrinsic = -2.0 * (dx * dy.conj()).imag
        omega = tr_curl + (mixed + intrinsic).sum(axis=(-1, -2))

        diff_om = np.where(self.omega_valid, omega - self.omega_ref, 0.0)
        loss_omega = (g_scale / self.omega_denom) * float(np.sum(diff_om ** 2))
        s_k = (2.0 * g_scale / self.omega_denom) * diff_om  # (nk,)

        # Adjoint w.r.t. curl_k -> G_AR
        occ = u[:, :, :nocc]
        P = occ @ adj(occ)
        sP_R = (self.phase_adj @ (s_k[:, None, None] * P).reshape(nk, -1)).reshape(len(self.r), nw, nw)
        G_AR[0] += (1j * self.rcart[:, 1])[:, None, None] * sP_R
        G_AR[1] += (-1j * self.rcart[:, 0])[:, None, None] * sP_R

        # Adjoint w.r.t. A_k from mixed term: G_Ay_eig has occ-emp block s_k * dx; G_Ax_eig has -s_k * dy
        Y_x = np.zeros((nk, nw, nw), dtype=complex)
        Y_y = np.zeros((nk, nw, nw), dtype=complex)
        Y_x[:, :nocc, nocc:] = -s_k[:, None, None] * dy
        Y_x[:, nocc:, :nocc] = (-s_k[:, None, None] * dy).conj().swapaxes(-1, -2)
        Y_y[:, :nocc, nocc:] = s_k[:, None, None] * dx
        Y_y[:, nocc:, :nocc] = (s_k[:, None, None] * dx).conj().swapaxes(-1, -2)
        G_A_eig[0] += Y_x
        G_A_eig[1] += Y_y

        # Adjoint w.r.t. D_x, D_y:
        # Xi_x = s_k * (ay_oe - i * dy), Xi_y = s_k * (-ax_oe + i * dx)
        xi_x = s_k[:, None, None] * (ay_oe - 1j * dy)
        xi_y = s_k[:, None, None] * (-ax_oe + 1j * dx)

        # w.r.t. dH^alpha: W_alpha has occ-emp block xi_alpha / gaps
        W_x = np.zeros((nk, nw, nw), dtype=complex)
        W_y = np.zeros((nk, nw, nw), dtype=complex)
        wx_oe = xi_x / gaps
        wy_oe = xi_y / gaps
        W_x[:, :nocc, nocc:] = wx_oe
        W_x[:, nocc:, :nocc] = wx_oe.conj().swapaxes(-1, -2)
        W_y[:, :nocc, nocc:] = wy_oe
        W_y[:, nocc:, :nocc] = wy_oe.conj().swapaxes(-1, -2)
        G_dH_eig[0] += W_x
        G_dH_eig[1] += W_y

        # w.r.t. E_n, E_m inside 1/(E_n - E_m)
        de_term = -2.0 * (wx_oe.conj() * dx + wy_oe.conj() * dy).real  # (nk, nocc, nemp)
        g_e_diag[:, :nocc] += de_term.sum(axis=-1)
        g_e_diag[:, nocc:] -= de_term.sum(axis=-2)

        # w.r.t. U from Tr(P curl), Re Tr(W dH), Re Tr(Y A)
        M_curl = np.zeros((nk, nw, nw), dtype=complex)
        M_curl[:, np.arange(nocc), np.arange(nocc)] = s_k[:, None]
        comm_om = (
            (M_curl @ curl_eig - curl_eig @ M_curl)
            + (W_x @ dh_eig[0] - dh_eig[0] @ W_x)
            + (W_y @ dh_eig[1] - dh_eig[1] @ W_y)
            + (Y_x @ a_eig[0] - a_eig[0] @ Y_x)
            + (Y_y @ a_eig[1] - a_eig[1] @ Y_y)
        )

        # Combine U-variation commutators Q_ab = comm_ab / (E_a - E_b) safely
        comm_tot = comm_opt + comm_om
        safe_ediff = np.abs(ediff) > 1e-6
        Q_eig = np.zeros_like(comm_tot)
        Q_eig[safe_ediff] = comm_tot[safe_ediff] / ediff[safe_ediff]

        G_H_eig += Q_eig
        G_H_eig[:, np.arange(nw), np.arange(nw)] += g_e_diag

        # Transform back to Wannier basis & pull back to R-space
        G_Hk = u @ G_H_eig @ u_adj
        G_dHk = [u @ G_dH_eig[axis] @ u_adj for axis in range(2)]
        G_Ak = [u @ G_A_eig[axis] @ u_adj for axis in range(2)]

        G_HR = (self.phase_adj @ G_Hk.reshape(nk, -1)).reshape(len(self.r), nw, nw)
        for axis in range(2):
            G_HR += (-1j * self.rcart[:, axis])[:, None, None] * (
                self.phase_adj @ G_dHk[axis].reshape(nk, -1)
            ).reshape(len(self.r), nw, nw)
            G_AR[axis] += (self.phase_adj @ G_Ak[axis].reshape(nk, -1)).reshape(len(self.r), nw, nw)

        # Ridge penalty on A_W (scaled by g_scale to match FixedHFitter lam convention!)
        loss_ridge = 0.0
        if lam > 0.0:
            dA = A_blocks - self.A_ref_ridge
            loss_ridge = float(g_scale * lam * np.sum(dA.real ** 2 + dA.imag ** 2))
            G_AR[0] += 2.0 * g_scale * lam * dA[0]
            G_AR[1] += 2.0 * g_scale * lam * dA[1]

        grad_x = np.r_[
            self.h_basis.gradient(G_HR),
            self.a_basis.gradient(G_AR[0]),
            self.a_basis.gradient(G_AR[1]),
        ]
        return loss_band + loss_opt + loss_omega + loss_ridge, grad_x

    def fit(self, h0, A0, alpha_geom=0.2, lam=0.0, maxiter=2000):
        x0 = self.pack(h0, A0)
        res = minimize(
            self.loss_and_grad,
            x0,
            args=(alpha_geom, lam),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, maxfun=maxiter * 10, ftol=1e-13, gtol=1e-7),
        )
        h_opt, A_opt = self.unpack(res.x)
        return h_opt, A_opt, res
