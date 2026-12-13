"""Uniform k-meshes, 1D/2D/3D finite-difference b-vector stencils, midpoint/exact overlaps, and SVD contraction clamping."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

from ..ir import AWError, ERR_RUNTIME, ERR_USAGE


@dataclass
class Neighbor:
    k_index: int  # 0-based index into kpoints
    b_vector: np.ndarray  # shape (3,) in 1/Angstrom
    weight: float
    overlap: np.ndarray  # shape (nb, nb) complex128


@dataclass
class KPoint:
    k_index: int
    neighbors: list[Neighbor]

    @property
    def n_neighbors(self) -> int:
        return len(self.neighbors)


def construct_kmesh(mesh: list[int] | tuple[int, int, int]) -> np.ndarray:
    """Construct uniform Gamma-centered fractional k-point mesh of shape (nk, 3)."""
    nx, ny, nz = int(mesh[0]), int(mesh[1]), int(mesh[2])
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise AWError(ERR_USAGE, f"kmesh entries must be positive, got {mesh}")
    pts = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                pts.append((ix / nx, iy / ny, iz / nz))
    return np.asarray(pts, dtype=np.float64)


def _kmesh_connected(mesh: tuple[int, int, int], steps: list[tuple[int, int, int]]) -> bool:
    nx, ny, nz = mesh
    visited = np.zeros((nx, ny, nz), dtype=bool)
    q: deque[tuple[int, int, int]] = deque([(0, 0, 0)])
    visited[0, 0, 0] = True
    count = 1
    while q:
        x, y, z = q.popleft()
        for sx, sy, sz in steps:
            for sgn in (1, -1):
                nx2 = (x + sgn * sx) % nx
                ny2 = (y + sgn * sy) % ny
                nz2 = (z + sgn * sz) % nz
                if not visited[nx2, ny2, nz2]:
                    visited[nx2, ny2, nz2] = True
                    count += 1
                    q.append((nx2, ny2, nz2))
    return count == nx * ny * nz


def _pair_col(v: np.ndarray) -> np.ndarray:
    return np.array([2.0 * v[0] ** 2, 2.0 * v[1] ** 2, 2.0 * v[2] ** 2, 2.0 * v[0] * v[1], 2.0 * v[0] * v[2], 2.0 * v[1] * v[2]], dtype=np.float64)


def _three_dimensional_stencil(mesh: tuple[int, int, int], rlat_cols: np.ndarray, max_range: int = 4) -> tuple[list[np.ndarray], list[float]]:
    target = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mesh_arr = np.asarray(mesh, dtype=np.float64)
    for r in range(1, max_range + 1):
        int_steps: list[tuple[int, int, int]] = []
        for ix in range(-r, r + 1):
            for iy in range(-r, r + 1):
                for iz in range(-r, r + 1):
                    t = (ix, iy, iz)
                    if not any(t):
                        continue
                    first_nz = next(x for x in t if x != 0)
                    if first_nz <= 0:
                        continue
                    if r > 1 and not all(abs(t[ax]) <= max(1, (mesh[ax] - 1) // 2) for ax in range(3)):
                        continue
                    int_steps.append(t)
        if not int_steps:
            continue
        vectors = [rlat_cols @ (np.asarray(t, dtype=np.float64) / mesh_arr) for t in int_steps]
        lens = [float(np.linalg.norm(v)) for v in vectors]
        perm = np.argsort(lens)
        if r > 1 and len(perm) > 64:
            perm = perm[:64]
        int_steps = [int_steps[i] for i in perm]
        vectors = [vectors[i] for i in perm]
        lens = [lens[i] for i in perm]

        shells: list[list[int]] = []
        for i, ln in enumerate(lens):
            if not shells or abs(ln - lens[shells[-1][0]]) > 1e-5 * max(1.0, ln):
                shells.append([i])
            else:
                shells[-1].append(i)

        # Pass 1: equal weight per symmetry shell
        for ns in range(1, len(shells) + 1):
            active_shells = shells[:ns]
            A_s = np.column_stack([sum(_pair_col(vectors[i]) for i in sh) for sh in active_shells])
            ws, rnorm = opt.nnls(A_s, target)
            if rnorm < 1e-9:
                used_shells = [s for s, w in enumerate(ws) if w > 1e-14]
                used_ids = [i for s in used_shells for i in active_shells[s]]
                if _kmesh_connected(mesh, [int_steps[i] for i in used_ids]):
                    b_out: list[np.ndarray] = []
                    w_out: list[float] = []
                    for s in used_shells:
                        for i in active_shells[s]:
                            b_out.append(vectors[i])
                            w_out.append(float(ws[s]))
                            b_out.append(-vectors[i])
                            w_out.append(float(ws[s]))
                    chk = sum(w * np.outer(b, b) for b, w in zip(b_out, w_out))
                    if np.linalg.norm(chk - np.eye(3)) < 1e-8:
                        return b_out, w_out

        # Pass 2: individual pairs weighted by 1 / ||b||^2
        for ns in range(1, len(shells) + 1):
            ids = [i for sh in shells[:ns] for i in sh]
            A = np.column_stack([_pair_col(vectors[i]) for i in ids])
            sc = np.array([1.0 / max(lens[i] ** 2, 1e-12) for i in ids], dtype=np.float64)
            xs, rnorm = opt.nnls(A * sc[None, :], target)
            ws = xs * sc
            if rnorm < 1e-9:
                used = [idx for idx, w in enumerate(ws) if w > 1e-14]
                used_ids = [ids[idx] for idx in used]
                if _kmesh_connected(mesh, [int_steps[i] for i in used_ids]):
                    b_out = [vectors[i] for i in used_ids] + [-vectors[i] for i in used_ids]
                    w_out = [float(ws[idx]) for idx in used] + [float(ws[idx]) for idx in used]
                    chk = sum(w * np.outer(b, b) for b, w in zip(b_out, w_out))
                    if np.linalg.norm(chk - np.eye(3)) < 1e-8:
                        return b_out, w_out

    raise AWError(ERR_RUNTIME, "No complete connected nonnegative 3D stencil found; use a less skewed reciprocal cell")


def compute_b_stencil(mesh: list[int] | tuple[int, int, int], rlat_cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute finite-difference b-vectors (nn, 3) and nonnegative weights (nn,) for the uniform k-mesh."""
    nx, ny, nz = int(mesh[0]), int(mesh[1]), int(mesh[2])
    rlat = np.asarray(rlat_cols, dtype=np.float64).reshape(3, 3)
    active = [ax for ax, m in enumerate((nx, ny, nz)) if m > 1]
    if len(active) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if len(active) == 1:
        ax = active[0]
        b1 = rlat[:, ax] / float((nx, ny, nz)[ax])
        w = 1.0 / (2.0 * float(np.dot(b1, b1)))
        return np.vstack([b1, -b1]), np.array([w, w], dtype=np.float64)
    if nz > 1 and nx > 1 and ny > 1:
        b_list, w_list = _three_dimensional_stencil((nx, ny, nz), rlat)
        return np.vstack(b_list), np.asarray(w_list, dtype=np.float64)

    # 2D case (one axis == 1)
    if len(active) == 2:
        a0, a1 = active
        m0, m1 = (nx, ny, nz)[a0], (nx, ny, nz)[a1]
        b1 = rlat[:, a0] / float(m0)
        b2 = rlat[:, a1] / float(m1)
        if abs(float(np.dot(b1, b2))) < 1e-10:
            b_vecs = [b1, b2, -b1, -b2]
            w_b = [1.0 / (2.0 * float(np.dot(v, v))) for v in b_vecs]
            return np.vstack(b_vecs), np.asarray(w_b, dtype=np.float64)
        # Non-orthogonal 2D 6-neighbor stencil in the span of b1, b2
        # Build orthonormal 2D basis e1, e2 spanning (b1, b2)
        e1 = b1 / np.linalg.norm(b1)
        b2_perp = b2 - np.dot(b2, e1) * e1
        e2 = b2_perp / np.linalg.norm(b2_perp)
        b5 = (b1 + b2) if np.linalg.norm(b1 + b2) < np.linalg.norm(b1 - b2) else (b1 - b2)
        b_vecs = [b1, b2, -b1, -b2, b5, -b5]
        A = np.zeros((3, 6), dtype=np.float64)
        for i, bv in enumerate(b_vecs):
            x = float(np.dot(bv, e1))
            y = float(np.dot(bv, e2))
            A[:, i] = [x * x, y * y, x * y]
        target = np.array([1.0, 1.0, 0.0], dtype=np.float64)
        w_b, _, _, _ = np.linalg.lstsq(A, target, rcond=None)
        if np.min(w_b) < -1e-12:
            # Fallback to NNLS on 2D shells
            w_b, rnorm = opt.nnls(A, target)
            if rnorm > 1e-9:
                raise AWError(ERR_RUNTIME, "2D reciprocal cell/mesh requires a less skewed cell or balanced mesh")
        return np.vstack(b_vecs), np.asarray(w_b, dtype=np.float64)

    # Fallback to general 3D stencil if 2 axes > 1 doesn't trigger above
    b_list, w_list = _three_dimensional_stencil((nx, ny, nz), rlat)
    return np.vstack(b_list), np.asarray(w_list, dtype=np.float64)


def midpoint_overlap(
    C_i: np.ndarray,
    C_j: np.ndarray,
    S_R: dict[tuple[int, int, int], sp.csc_matrix],
    k_i: np.ndarray,
    rlat_cols: np.ndarray,
    orbital_positions: np.ndarray,
    b_vector: np.ndarray,
) -> np.ndarray:
    """Compute midpoint LCAO overlap M(k_i, b) = C_i^H P(b/2) S_mid P(b/2) C_j."""
    delta_frac = np.linalg.solve(rlat_cols, b_vector)
    k_mid = np.asarray(k_i, dtype=np.float64) + 0.5 * delta_frac
    phases_ao = np.exp(-1j * (orbital_positions.T @ (0.5 * b_vector)))
    Cj_p = phases_ao[:, None] * C_j
    Y = np.zeros_like(Cj_p, dtype=np.complex128)
    for r_vec, blk in S_R.items():
        ph = np.exp(2j * np.pi * (k_mid[0] * r_vec[0] + k_mid[1] * r_vec[1] + k_mid[2] * r_vec[2]))
        Y += 0.5 * ph * (blk @ Cj_p) + 0.5 * np.conj(ph) * (blk.getH() @ Cj_p)
    Ci_p = (np.conj(phases_ao)[:, None] * C_i)
    return Ci_p.conj().T @ Y


def _match_k_index(ks: np.ndarray, k_target_cart: np.ndarray, rlat_cols: np.ndarray) -> int:
    rk = np.linalg.solve(rlat_cols, k_target_cart)
    rk = rk - np.floor(rk + 1e-8)
    dists = np.linalg.norm(ks - rk[None, :], axis=1)
    idx = int(np.argmin(dists))
    if dists[idx] > 1e-6:
        raise AWError(ERR_RUNTIME, f"No matching k-point found on mesh for target {rk}")
    return idx


def build_kpoints(
    mesh: list[int] | tuple[int, int, int],
    rlat_cols: np.ndarray,
    C_list: list[np.ndarray],
    S_R: dict[tuple[int, int, int], sp.csc_matrix],
    orbital_positions: np.ndarray,
    *,
    exact_overlap_fn: Optional[Callable[[int, int, np.ndarray], np.ndarray]] = None,
) -> list[KPoint]:
    """Build neighbor-graph KPoints with exact conjugate reciprocity M(k+b, -b) = M(k, b)^H."""
    ks = construct_kmesh(mesh)
    nk = len(ks)
    b_vecs, weights = compute_b_stencil(mesh, rlat_cols)
    nn = len(b_vecs)

    jk_mat = np.zeros((nk, nn), dtype=int)
    for ik in range(nk):
        k_cart = rlat_cols @ ks[ik]
        for j in range(nn):
            jk_mat[ik, j] = _match_k_index(ks, k_cart + b_vecs[j], rlat_cols)

    opp = np.full(nn, -1, dtype=int)
    for j in range(nn):
        for j2 in range(nn):
            if np.linalg.norm(b_vecs[j] + b_vecs[j2]) < 1e-8:
                opp[j] = j2
                break

    ov_mat: dict[tuple[int, int], np.ndarray] = {}
    for ik in range(nk):
        for j in range(nn):
            if (ik, j) in ov_mat:
                continue
            jk = int(jk_mat[ik, j])
            if exact_overlap_fn is not None:
                M = exact_overlap_fn(ik, jk, b_vecs[j])
            else:
                M = midpoint_overlap(C_list[ik], C_list[jk], S_R, ks[ik], rlat_cols, orbital_positions, b_vecs[j])
            M = np.asarray(M, dtype=np.complex128)
            ov_mat[(ik, j)] = M
            oj = int(opp[j])
            if oj >= 0 and not (ik == jk and j == oj):
                ov_mat[(jk, oj)] = M.conj().T.copy()

    kpoints: list[KPoint] = []
    for ik in range(nk):
        neighbors = [
            Neighbor(
                k_index=int(jk_mat[ik, j]),
                b_vector=b_vecs[j].copy(),
                weight=float(weights[j]),
                overlap=ov_mat[(ik, j)],
            )
            for j in range(nn)
        ]
        kpoints.append(KPoint(k_index=ik, neighbors=neighbors))
    return kpoints


def clamp_overlaps(kpoints: list[KPoint], *, apply: bool = True) -> tuple[list[KPoint], float, int]:
    """Audit (and optionally SVD-clamp) singular values of M(k, b) to <= 1.0 while preserving reciprocity."""
    nk = len(kpoints)
    smax_all = 0.0
    n_clamped = 0
    new_kpts = [
        KPoint(
            k_index=kp.k_index,
            neighbors=[
                Neighbor(k_index=nb.k_index, b_vector=nb.b_vector.copy(), weight=nb.weight, overlap=nb.overlap.copy())
                for nb in kp.neighbors
            ],
        )
        for kp in kpoints
    ]
    done: set[tuple[int, int]] = set()
    for ik in range(nk):
        for j, nb in enumerate(new_kpts[ik].neighbors):
            if (ik, j) in done:
                continue
            u, s, vh = np.linalg.svd(nb.overlap, full_matrices=False)
            s0 = float(s[0]) if len(s) else 0.0
            smax_all = max(smax_all, s0)
            if s0 > 1.0 + 1e-9:
                n_clamped += 1
                if apply:
                    mc = (u * np.minimum(s, 1.0)) @ vh
                    nb.overlap = mc
                    jk = nb.k_index
                    for j2, nb2 in enumerate(new_kpts[jk].neighbors):
                        if nb2.k_index == ik and np.linalg.norm(nb2.b_vector + nb.b_vector) < 1e-8:
                            nb2.overlap = mc.conj().T.copy()
                            done.add((jk, j2))
                            break
            done.add((ik, j))
    return new_kpts, smax_all, n_clamped
