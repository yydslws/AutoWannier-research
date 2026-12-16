"""Wannier90 exporters (`wannier90_hr.dat`, `wannier90_tb.dat`, `wannier90_centres.xyz`) and Bloch Fourier roundtrip."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


def compute_ws_cells(lattice_cols: Optional[np.ndarray], mesh: list[int] | tuple[int, int, int]) -> tuple[list[tuple[int, int, int]], list[int], str]:
    """Compute Wigner-Seitz R-vectors and degeneracies for the supercell mesh."""
    m = [int(x) for x in mesh]
    if lattice_cols is None or not any(x > 1 for x in m):
        ranges = [range(-(x // 2), x // 2 + 1) if x > 1 else [0] for x in m]
        cells = [(rx, ry, rz) for rx in ranges[0] for ry in ranges[1] for rz in ranges[2]]
        degs = [2 ** sum(1 for ax in range(3) if m[ax] > 1 and 2 * abs(r[ax]) == m[ax]) for r in cells]
        return cells, degs, "AutoWannier mesh Fourier interpolation (eV)"

    lat = np.asarray(lattice_cols, dtype=np.float64).reshape(3, 3)
    super_lat = lat * np.asarray(m, dtype=np.float64)[None, :]
    t_ranges = [range(-2, 3) if x > 1 else [0] for x in m]
    T_vecs = np.array([(tx, ty, tz) for tx in t_ranges[0] for ty in t_ranges[1] for tz in t_ranges[2]], dtype=np.float64)
    T_cart = T_vecs @ super_lat.T  # shape (nT, 3)

    r_ranges = [range(-x, x + 1) if x > 1 else [0] for x in m]
    cells: list[tuple[int, int, int]] = []
    degs: list[int] = []
    tol = 1e-5
    for rx in r_ranges[0]:
        for ry in r_ranges[1]:
            for rz in r_ranges[2]:
                R_cart = lat @ np.array([rx, ry, rz], dtype=np.float64)
                d0 = float(np.sum(R_cart ** 2))
                dists = np.sum((R_cart[None, :] - T_cart) ** 2, axis=1)
                d_min = float(np.min(dists))
                if d0 <= d_min + tol:
                    deg = int(np.sum(np.abs(dists - d0) <= tol))
                    cells.append((rx, ry, rz))
                    degs.append(max(1, deg))
    return cells, degs, "AutoWannier Wigner-Seitz Fourier interpolation (eV)"


def _bloch_to_hr_blocks(
    H_k_list: list[np.ndarray],
    ks: np.ndarray,
    cells: list[tuple[int, int, int]],
) -> np.ndarray:
    nk = len(H_k_list)
    nw = H_k_list[0].shape[0]
    H_k_arr = np.asarray(H_k_list, dtype=np.complex128)  # (nk, nw, nw)
    R_arr = np.asarray(cells, dtype=np.float64)  # (nr, 3)
    phases = np.exp(-2j * np.pi * (R_arr @ ks.T)) / float(nk)  # (nr, nk)
    H_R = np.einsum("rk,kij->rij", phases, H_k_arr)
    # Enforce exact real-space Hermiticity H(-R) = H(R)^H across paired cells
    idx_map = {c: idx for idx, c in enumerate(cells)}
    H_R_herm = H_R.copy()
    for idx, r in enumerate(cells):
        nr = (-r[0], -r[1], -r[2])
        if nr in idx_map:
            j = idx_map[nr]
            H_R_herm[idx] = 0.5 * (H_R[idx] + H_R[j].conj().T)
    return H_R_herm


def write_wannier_hr(
    path: str | Path,
    H_k_list: list[np.ndarray],
    ks: np.ndarray,
    mesh: list[int] | tuple[int, int, int],
    *,
    lattice_cols: Optional[np.ndarray] = None,
) -> tuple[list[tuple[int, int, int]], list[int], np.ndarray]:
    """Write standard `wannier90_hr.dat` and return (cells, degeneracies, H_R)."""
    nw = H_k_list[0].shape[0]
    cells, degs, header = compute_ws_cells(lattice_cols, mesh)
    H_R = _bloch_to_hr_blocks(H_k_list, ks, cells)

    lines: list[str] = [header, str(nw), str(len(cells))]
    for start in range(0, len(degs), 15):
        lines.append(" ".join(str(d) for d in degs[start : start + 15]))
    for r_idx, (rx, ry, rz) in enumerate(cells):
        hr = H_R[r_idx]
        for j in range(nw):
            for i in range(nw):
                v = hr[i, j]
                lines.append(f"{rx:5d} {ry:5d} {rz:5d} {i + 1:5d} {j + 1:5d} {v.real:22.15e} {v.imag:22.15e}")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cells, degs, H_R


def read_wannier_hr(path: str | Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Read `wannier90_hr.dat` -> (nw, R (nr,3) int, deg (nr,), H (nr, nw, nw))."""
    hr_path = Path(path)
    with hr_path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty hr.dat file: {hr_path}")
        line = ""
        while not line:
            nxt = fh.readline()
            if not nxt:
                raise ValueError(f"Unexpected EOF reading nw in {hr_path}")
            line = nxt.strip()
        nw = int(line)
        line = ""
        while not line:
            nxt = fh.readline()
            if not nxt:
                raise ValueError(f"Unexpected EOF reading nr in {hr_path}")
            line = nxt.strip()
        nr = int(line)
        deg: list[int] = []
        while len(deg) < nr:
            nxt = fh.readline()
            if not nxt:
                raise ValueError(f"Unexpected EOF reading degeneracies in {hr_path}")
            deg.extend(int(x) for x in nxt.split())
        deg_arr = np.asarray(deg[:nr], dtype=np.float64)
        if np.any(deg_arr <= 0):
            raise ValueError(f"Invalid non-positive degeneracy in {hr_path}")
        body = fh.read()

    raw = np.fromstring(body, dtype=np.float64, sep=" ")
    expected = nr * nw * nw * 7
    if raw.size != expected:
        raise ValueError(f"Malformed hr.dat body in {hr_path}: expected {expected} numbers, got {raw.size}")
    arr = raw.reshape(nr, nw * nw, 7)
    r_int = np.rint(arr[:, :, :3]).astype(int)
    r_vecs = r_int[:, 0, :].copy()
    if not np.all(r_int == r_vecs[:, None, :]):
        bad = np.argwhere(np.any(r_int != r_vecs[:, None, :], axis=2))[0]
        ir, k = int(bad[0]), int(bad[1])
        raise ValueError(f"Inconsistent R {tuple(r_int[ir, k])} != {tuple(r_vecs[ir])} in {hr_path}")
    m_idx = np.rint(arr[:, :, 3]).astype(int)
    n_idx = np.rint(arr[:, :, 4]).astype(int)
    if np.any((m_idx < 1) | (m_idx > nw) | (n_idx < 1) | (n_idx > nw)):
        bad = np.argwhere((m_idx < 1) | (m_idx > nw) | (n_idx < 1) | (n_idx > nw))[0]
        ir, k = int(bad[0]), int(bad[1])
        raise ValueError(f"Orbital index ({int(m_idx[ir, k])}, {int(n_idx[ir, k])}) out of range 1..{nw} in {hr_path}")
    H = np.zeros((nr, nw, nw), dtype=np.complex128)
    r_grid = np.broadcast_to(np.arange(nr)[:, None], (nr, nw * nw))
    H[r_grid, m_idx - 1, n_idx - 1] = arr[:, :, 5] + 1j * arr[:, :, 6]
    return nw, r_vecs, deg_arr, H


def read_wannier_tb(path: str | Path) -> tuple[np.ndarray, np.ndarray, float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read `wannier90_tb.dat` -> (A_rows, B_rows, vol, nw, R, deg, H, pos)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    A = np.array([[float(x) for x in lines[i].split()] for i in (1, 2, 3)], dtype=np.float64)
    nw = int(lines[4].strip())
    nr = int(lines[5].strip())
    deg: list[int] = []
    idx = 6
    while len(deg) < nr:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg_arr = np.asarray(deg[:nr], dtype=np.float64)
    R = np.zeros((nr, 3), dtype=int)
    H = np.zeros((nr, nw, nw), dtype=np.complex128)
    for ir in range(nr):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        R[ir] = [int(x) for x in lines[idx].split()]
        idx += 1
        for _ in range(nw * nw):
            p = lines[idx].split()
            idx += 1
            H[ir, int(p[0]) - 1, int(p[1]) - 1] = float(p[2]) + 1j * float(p[3])
    pos = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
    for ir in range(nr):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines):
            break
        idx += 1
        for _ in range(nw * nw):
            p = lines[idx].split()
            idx += 1
            m, n = int(p[0]) - 1, int(p[1]) - 1
            pos[ir, 0, m, n] = float(p[2]) + 1j * float(p[3])
            pos[ir, 1, m, n] = float(p[4]) + 1j * float(p[5])
            pos[ir, 2, m, n] = float(p[6]) + 1j * float(p[7])
    B = 2.0 * np.pi * np.linalg.inv(A).T
    vol = float(abs(np.linalg.det(A)))
    return A, B, vol, nw, R, deg_arr, H, pos


def eval_hr_bloch(
    R: np.ndarray,
    deg: np.ndarray,
    H_R: np.ndarray,
    k_fracs: np.ndarray,
    *,
    return_vectors: bool = False,
    batch_size: int = 1024,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate Bloch eigenvalues (and optionally eigenvectors) from real-space Wannier HR model."""
    kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
    nk = len(kfs)
    nw = H_R.shape[1]
    if nk == 0:
        empty_e = np.zeros((0, nw), dtype=np.float64)
        return (empty_e, np.zeros((0, nw, nw), dtype=np.complex128)) if return_vectors else empty_e
    evals_out = np.empty((nk, nw), dtype=np.float64)
    evecs_out = np.empty((nk, nw, nw), dtype=np.complex128) if return_vectors else None
    R_f = np.asarray(R, dtype=np.float64)
    H_weighted = (H_R / np.asarray(deg, dtype=np.float64)[:, None, None]).reshape(H_R.shape[0], nw * nw)
    two_pi_i = 2j * np.pi
    for s in range(0, nk, batch_size):
        kf = kfs[s : s + batch_size]
        phases = np.exp(two_pi_i * (kf @ R_f.T))
        Hk = (phases @ H_weighted).reshape(len(kf), nw, nw)
        Hk = 0.5 * (Hk + np.swapaxes(Hk.conj(), -1, -2))
        if return_vectors:
            e, v = np.linalg.eigh(Hk)
            evals_out[s : s + len(kf)] = e
            assert evecs_out is not None
            evecs_out[s : s + len(kf)] = v
        else:
            evals_out[s : s + len(kf)] = np.linalg.eigvalsh(Hk)
    if return_vectors:
        assert evecs_out is not None
        return evals_out, evecs_out
    return evals_out


def verify_hr_roundtrip(hr_path: str | Path, H_k_list: list[np.ndarray], ks: np.ndarray) -> float:
    """Verify on-grid eigenvalue parity between written wannier90_hr.dat and in-memory H(k)."""
    _, R, deg, H_R = read_wannier_hr(hr_path)
    eigs_rt = eval_hr_bloch(R, deg, H_R, ks)
    max_diff = 0.0
    for ik, Hk in enumerate(H_k_list):
        Hk_h = 0.5 * (Hk + Hk.conj().T)
        ev_mem = la.eigvalsh(Hk_h)
        max_diff = max(max_diff, float(np.max(np.abs(eigs_rt[ik] - ev_mem))))
    return max_diff


def _bloch_sparse(blocks: dict[tuple[int, int, int], sp.csc_matrix], k_frac: np.ndarray) -> sp.csc_matrix:
    first_val = next(iter(blocks.values()))
    n = first_val.shape[0]
    acc = sp.csc_matrix((n, n), dtype=np.complex128)
    for r, mat in blocks.items():
        ph = np.exp(2j * np.pi * (k_frac[0] * r[0] + k_frac[1] * r[1] + k_frac[2] * r[2]))
        acc = acc + ph * mat
    return acc


def write_wannier_tb(
    path: str | Path,
    lattice_cols: np.ndarray,
    cells: list[tuple[int, int, int]],
    degs: list[int],
    H_R: np.ndarray,
    ks: np.ndarray,
    C_list: list[np.ndarray],
    frames: list[np.ndarray],
    S_list: list[np.ndarray],
    kpoints: Optional[list[Any]] = None,
    *,
    R_pos: Optional[tuple[dict[tuple[int, int, int], sp.csc_matrix], ...]] = None,
) -> str:
    """Write `wannier90_tb.dat` using exact AO position_matrix when available, else finite-difference overlap."""
    nw = H_R.shape[1]
    nr = len(cells)
    nk = len(frames)
    lat = np.asarray(lattice_cols, dtype=np.float64).reshape(3, 3)

    connection = np.zeros((nw, nw, 3, nk), dtype=np.complex128)
    if R_pos is not None:
        n_ao = C_list[0].shape[0]
        W_arr = np.stack([C_list[k] @ frames[k] for k in range(nk)], axis=2)  # (n_ao, nw, nk)
        R_arr = np.asarray(cells, dtype=np.float64)
        phase_inv = np.exp(-2j * np.pi * (ks @ R_arr.T)) / float(nk)  # (nk, nr)
        W_R = W_arr.reshape(n_ao * nw, nk) @ phase_inv  # (n_ao*nw, nr)
        deg_arr = np.asarray(degs, dtype=np.float64)
        dW_spec = []
        for axis in range(3):
            # lattice_cols[axis, :] @ R_arr.T gives Cartesian axis component of R
            R_a = R_arr @ lat[axis, :]
            phase_da = ((1j * R_a / deg_arr)[:, None]) * np.exp(2j * np.pi * (R_arr @ ks.T))  # (nr, nk)
            dW_spec.append((W_R @ phase_da).reshape(n_ao, nw, nk))
        for k in range(nk):
            Wk = W_arr[:, :, k]
            SWk = S_list[k] @ Wk
            kv = ks[k]
            for axis in range(3):
                rk = _bloch_sparse(R_pos[axis], kv)
                grad_term = 1j * (SWk.conj().T @ dW_spec[axis][:, :, k])
                A_raw = Wk.conj().T @ (rk.getH() @ Wk) + grad_term
                connection[:, :, axis, k] = 0.5 * (A_raw + A_raw.conj().T)
        header = "AutoWannier Wannier90 tb (exact AO position_matrix.h5, spectral WS derivative)"
        pos_quality = "exact"
    else:
        for k in range(nk):
            for nei in kpoints[k].neighbors:
                M = frames[k].conj().T @ nei.overlap @ frames[nei.k_index]
                A = (M - M.conj().T) / 2j
                np.fill_diagonal(A, np.angle(np.diag(M)))
                for axis in range(3):
                    connection[:, :, axis, k] -= nei.weight * nei.b_vector[axis] * A
        header = "AutoWannier Wannier90 tb (finite-difference overlap approx; spectra/DOS only)"
        pos_quality = "finite_diff_fallback"

    lines: list[str] = [header]
    for col in range(3):
        lines.append(" ".join(f"{lat[row, col]:.15e}" for row in range(3)))
    lines.append(str(nw))
    lines.append(str(nr))
    for start in range(0, nr, 15):
        lines.append(" ".join(str(d) for d in degs[start : start + 15]))

    for r_idx, cell in enumerate(cells):
        lines.append("")
        lines.append(" ".join(str(c) for c in cell))
        hr = H_R[r_idx]
        for n in range(nw):
            for m in range(nw):
                v = hr[m, n]
                lines.append(f"{m + 1} {n + 1} {v.real:.15e} {v.imag:.15e}")

    R_arr = np.asarray(cells, dtype=np.float64)
    # r(R) = (1/nk) sum_k exp(-2pi i k.R) A(k)
    r_phases = np.exp(-2j * np.pi * (R_arr @ ks.T)) / float(nk)  # (nr, nk)
    r_blocks = np.einsum("rk,mnak->rmna", r_phases, connection)  # (nr, nw, nw, 3)

    for r_idx, cell in enumerate(cells):
        lines.append("")
        lines.append(" ".join(str(c) for c in cell))
        rb = r_blocks[r_idx]
        for n in range(nw):
            for m in range(nw):
                vx, vy, vz = rb[m, n, 0], rb[m, n, 1], rb[m, n, 2]
                lines.append(
                    f"{m + 1} {n + 1} "
                    f"{vx.real:.15e} {vx.imag:.15e} "
                    f"{vy.real:.15e} {vy.imag:.15e} "
                    f"{vz.real:.15e} {vz.imag:.15e}"
                )

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pos_quality


def write_centres_xyz(
    path: str | Path,
    C_list: list[np.ndarray],
    frames: list[np.ndarray],
    S_list: list[np.ndarray],
    orbital_positions: np.ndarray,
) -> np.ndarray:
    """Write Wannier function centres in XYZ format (Angstrom) from AO orbital weights."""
    nk = len(frames)
    nw = frames[0].shape[1]
    centres = np.zeros((3, nw), dtype=np.float64)
    for k in range(nk):
        W = C_list[k] @ frames[k]
        SW = S_list[k] @ W
        weights = np.real(np.conj(W) * SW)
        for m in range(nw):
            w = weights[:, m]
            denom = float(np.sum(w))
            scale = 1.0 / denom if abs(denom) > 1e-12 else 1.0 / float(W.shape[0])
            centres[:, m] += (orbital_positions @ w) * scale
    centres /= float(nk)

    lines = [str(nw), "AutoWannier Wannier centres (Angstrom)"]
    for m in range(nw):
        lines.append(f"X {centres[0, m]:.10f} {centres[1, m]:.10f} {centres[2, m]:.10f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return centres


def write_wannier_spn(
    path: str | Path,
    spin_k_list: list[np.ndarray] | np.ndarray,
    *,
    header: str = "AutoWannier spin matrices (Pauli sigma_alpha)",
    input_is_spin_half: bool = True,
) -> Path:
    """Write Wannier90 formatted `.spn` storing upper-triangular packed Pauli sigma_alpha(k) (m <= n)."""
    nk = len(spin_k_list)
    first = np.asarray(spin_k_list[0], dtype=np.complex128)
    nb = first.shape[1]
    scale = 2.0 if input_is_spin_half else 1.0
    lines: list[str] = [header[:60], f"{nb} {nk}"]
    for ik in range(nk):
        sk = np.asarray(spin_k_list[ik], dtype=np.complex128) * scale
        for n in range(nb):
            for m in range(n + 1):
                sx, sy, sz = sk[0, m, n], sk[1, m, n], sk[2, m, n]
                lines.append(f"{sx.real:26.16e} {sx.imag:26.16e}")
                lines.append(f"{sy.real:26.16e} {sy.imag:26.16e}")
                lines.append(f"{sz.real:26.16e} {sz.imag:26.16e}")
    out = Path(path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def read_wannier_spn(
    path: str | Path,
    *,
    return_spin_half: bool = True,
) -> tuple[str, int, int, np.ndarray]:
    """Read Wannier90 formatted `.spn` -> (header, nb, nk, S_k of shape (nk, 3, nb, nb))."""
    raw_lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = raw_lines[0].strip()
    tokens: list[str] = []
    for ln in raw_lines[1:]:
        s = ln.strip()
        if s:
            tokens.extend(s.split())
    nb, nk = int(tokens[0]), int(tokens[1])
    vals = [float(x) for x in tokens[2:]]
    scale = 0.5 if return_spin_half else 1.0
    out = np.zeros((nk, 3, nb, nb), dtype=np.complex128)
    pos = 0
    for ik in range(nk):
        for n in range(nb):
            for m in range(n + 1):
                sx = complex(vals[pos], vals[pos + 1]) * scale
                sy = complex(vals[pos + 2], vals[pos + 3]) * scale
                sz = complex(vals[pos + 4], vals[pos + 5]) * scale
                pos += 6
                out[ik, 0, m, n] = sx
                out[ik, 1, m, n] = sy
                out[ik, 2, m, n] = sz
                if m != n:
                    out[ik, 0, n, m] = np.conj(sx)
                    out[ik, 1, n, m] = np.conj(sy)
                    out[ik, 2, n, m] = np.conj(sz)
    return header, nb, nk, out
