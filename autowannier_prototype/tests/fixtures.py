"""Synthetic DeepH v0 / DeepH v1 / entangled / spinful test fixtures."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


def write_deeph_v0(
    path: str | Path,
    *,
    seed: int = 20261208,
    collinear: bool = False,
    compound_complex: bool = False,
    entangled: bool = False,
    noncollinear_soc: bool = False,
) -> Path:
    """Write a DeepH v0 directory (compatible with tests/cli/fewband_fixture.py)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    counts = [4, 4]
    n = sum(counts)
    starts = [0, 4, 8]

    if entangled:
        diag_e = np.array([-3.0, -1.8, -0.6, 0.2, 0.9, 1.8, 3.2, 4.5])
    else:
        diag_e = np.array([-6.0, -5.0, -4.5, -4.0, 1.0, 1.5, 2.0, 2.5])

    rnd0 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h0 = np.diag(diag_e) + 0.05 * (rnd0 + rnd0.conj().T)
    hx = 0.3 * (rng.normal(size=(n, n)) + 0.3j * rng.normal(size=(n, n)))
    hy = 0.3 * (rng.normal(size=(n, n)) + 0.3j * rng.normal(size=(n, n)))
    if entangled:
        hx *= 1.4
        hy *= 1.4
    sx = 0.02 * rng.normal(size=(n, n))
    sy = 0.02 * rng.normal(size=(n, n))

    hopping = {
        (0, 0, 0): h0,
        (1, 0, 0): hx,
        (-1, 0, 0): hx.conj().T,
        (0, 1, 0): hy,
        (0, -1, 0): hy.conj().T,
    }
    overlap = {
        (0, 0, 0): np.eye(n, dtype=np.complex128),
        (1, 0, 0): sx + 0j,
        (-1, 0, 0): sx.T + 0j,
        (0, 1, 0): sy + 0j,
        (0, -1, 0): sy.T + 0j,
    }

    if noncollinear_soc:
        # Build TRS-preserving spinor Hamiltonian: H_uu = H0, H_dd = H0*, H_ud = A, H_du = -A*
        # Hermiticity of H(-R) = H(R)^H requires A(-R) = -A(R)^T!
        # Let's construct spin-orbit hopping satisfying H(-R) = H(R)^H and TRS H_ud = -conj(H_du).
        hopping_soc = {}
        for r, b in hopping.items():
            # For TRS + Hermiticity: H_uu(-R) = H_uu(R)^H; H_dd(R) = conj(H_uu(R))
            # H_ud(0) = i * antisym_real; H_ud(R) + H_ud(-R)^T = 0
            if r == (0, 0, 0):
                a0 = 0.08j * np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=np.complex128)
                a0_full = np.kron(np.eye(2), a0)
                huu = b
                hdd = b.conj()
                hud = a0_full
                hdu = -a0_full.conj()
                # Hermitize exact block
                full = np.block([[huu, hud], [hdu, hdd]])
                full = 0.5 * (full + full.conj().T)
                hopping_soc[r] = full
            elif r in ((1, 0, 0), (0, 1, 0)):
                hud = 0.03 * np.eye(n, dtype=np.complex128)
                hdu = -hud.conj()
                full = np.block([[b, hud], [hdu, b.conj()]])
                hopping_soc[r] = full
                nr = (-r[0], -r[1], -r[2])
                hopping_soc[nr] = full.conj().T
        hopping = hopping_soc

    spinful_flag = bool(collinear or noncollinear_soc)
    compound_dt = np.dtype([("r", np.float64), ("i", np.float64)])

    for name, blocks in (("hamiltonians.h5", hopping), ("overlaps.h5", overlap)):
        with h5py.File(p / name, "w") as f:
            for r, m in blocks.items():
                for i in range(2):
                    for j in range(2):
                        key = f"[{r[0]},{r[1]},{r[2]},{i + 1},{j + 1}]"
                        if noncollinear_soc and name == "hamiltonians.h5":
                            # Per-atom [up; dn] ordering from 2n x 2n block
                            r_up = slice(starts[i], starts[i] + counts[i])
                            r_dn = slice(n + starts[i], n + starts[i] + counts[i])
                            c_up = slice(starts[j], starts[j] + counts[j])
                            c_dn = slice(n + starts[j], n + starts[j] + counts[j])
                            b = np.block([
                                [m[r_up, c_up], m[r_up, c_dn]],
                                [m[r_dn, c_up], m[r_dn, c_dn]],
                            ])
                        else:
                            b = m[starts[i] : starts[i] + counts[i], starts[j] : starts[j] + counts[j]]
                            if collinear and name == "hamiltonians.h5":
                                z = np.zeros_like(b)
                                shift = 0.2 * np.eye(len(b)) if (r == (0, 0, 0) and i == j) else 0 * b
                                b = np.block([[b, z], [z, b + shift]])
                        if compound_complex:
                            arr = np.empty(b.shape, dtype=compound_dt)
                            arr["r"] = b.real
                            arr["i"] = b.imag
                            f.create_dataset(key, data=arr)
                        else:
                            f.create_dataset(key, data=b)

    a, c = 3.0, 20.0
    (p / "orbital_types.dat").write_text("0 1\n0 1\n", encoding="utf-8")
    (p / "element.dat").write_text("Si\nSi\n", encoding="utf-8")
    np.savetxt(p / "rlat.dat", np.diag([2 * np.pi / a, 2 * np.pi / a, 2 * np.pi / c]))
    np.savetxt(p / "lat.dat", np.diag([a, a, c]))
    np.savetxt(p / "site_positions.dat", np.array([[0.0, 1.5], [0.0, 1.5], [7.0, 7.0]]))

    if entangled:
        ef = 0.0
    else:
        lower, upper = -np.inf, np.inf
        for kx in np.linspace(0, 1, 11):
            for ky in np.linspace(0, 1, 11):
                k = np.array([kx, ky, 0.0])
                sk = sum(np.exp(2j * np.pi * (k @ np.array(r))) * m for r, m in overlap.items())
                if noncollinear_soc:
                    # Expand overlap to spinor
                    s_full = np.zeros((2 * n, 2 * n), dtype=np.complex128)
                    for i in range(2):
                        for j in range(2):
                            blk = sk[starts[i] : starts[i] + counts[i], starts[j] : starts[j] + counts[j]]
                            s_full[2 * starts[i] : 2 * starts[i] + counts[i], 2 * starts[j] : 2 * starts[j] + counts[j]] = blk
                            s_full[2 * starts[i] + counts[i] : 2 * starts[i + 1], 2 * starts[j] + counts[j] : 2 * starts[j + 1]] = blk
                    hk = sum(np.exp(2j * np.pi * (k @ np.array(r))) * m for r, m in hopping.items())
                    # Permute hk from [up_all, dn_all] to per-atom [up, dn] matching s_full
                    perm = np.array([0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15])
                    hk = hk[np.ix_(perm, perm)]
                    l, v = np.linalg.eigh(s_full)
                    x = v @ np.diag(l ** -0.5) @ v.conj().T
                    e = np.linalg.eigvalsh(x @ (0.5 * (hk + hk.conj().T)) @ x)
                    lower, upper = max(lower, e[7]), min(upper, e[8])
                else:
                    hk = sum(np.exp(2j * np.pi * (k @ np.array(r))) * m for r, m in hopping.items())
                    l, v = np.linalg.eigh(sk)
                    x = v @ np.diag(l ** -0.5) @ v.conj().T
                    e = np.linalg.eigvalsh(x @ (0.5 * (hk + hk.conj().T)) @ x)
                    lower, upper = max(lower, e[3]), min(upper, e[4])
        ef = float(0.5 * (lower + upper))

    (p / "info.json").write_text(
        json.dumps(
            {
                "fermi_level": ef,
                "isspinful": spinful_flag,
                "n_valence": 16 if noncollinear_soc else 8,
                "isorthogonal": False,
            }
        ),
        encoding="utf-8",
    )
    return p


def _pack_v1_csr(path: Path, blocks: dict[tuple[int, int, int], np.ndarray], counts: list[int], *, position_blocks=None) -> None:
    starts = np.cumsum([0] + counts)
    pairs = []
    bounds = [0]
    shapes = []
    entries = []
    for r, mat in blocks.items():
        for i, ci in enumerate(counts):
            for j, cj in enumerate(counts):
                pairs.append([r[0], r[1], r[2], i, j])
                shapes.append([ci, cj])
                if position_blocks is None:
                    blk = mat[starts[i] : starts[i] + ci, starts[j] : starts[j] + cj]
                    entries.append(blk.ravel())
                    bounds.append(bounds[-1] + ci * cj)
                else:
                    cols = []
                    for ax in range(3):
                        blk = position_blocks[ax][r][starts[i] : starts[i] + ci, starts[j] : starts[j] + cj]
                        cols.append(blk.ravel())
                    entries.append(np.column_stack(cols))
                    bounds.append(bounds[-1] + ci * cj)
    with h5py.File(path, "w") as f:
        f.create_dataset("atom_pairs", data=np.asarray(pairs, dtype=np.int64))
        f.create_dataset("chunk_boundaries", data=np.asarray(bounds, dtype=np.int64))
        f.create_dataset("chunk_shapes", data=np.asarray(shapes, dtype=np.int64))
        f.create_dataset("entries", data=np.concatenate(entries, axis=0))


def write_deeph_v1(
    path: str | Path,
    *,
    seed: int = 20261209,
    spinful: bool = False,
    pre_doubled_overlap: bool = False,
    include_position_matrix: bool = True,
) -> Path:
    """Write a DeepH v1 (DeepH-pack) directory with POSCAR, info.json, CSR H/S, and optional position_matrix.h5."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    orb_counts = [4, 4]
    n_spat = sum(orb_counts)
    mult = 2 if spinful else 1
    counts = [c * mult for c in orb_counts]
    n = sum(counts)

    # Spatial H and S blocks
    h0_sp = np.diag([-5.5, -4.8, -4.2, -3.7, 1.2, 1.7, 2.2, 2.8]) + 0.04 * (
        lambda a: a + a.conj().T
    )(rng.normal(size=(n_spat, n_spat)))
    hx_sp = 0.25 * rng.normal(size=(n_spat, n_spat))
    hy_sp = 0.25 * rng.normal(size=(n_spat, n_spat))
    sx_sp = 0.02 * rng.normal(size=(n_spat, n_spat))
    sy_sp = 0.02 * rng.normal(size=(n_spat, n_spat))

    def _lift(m: np.ndarray) -> np.ndarray:
        if not spinful:
            return m.astype(np.complex128)
        out = np.zeros((n, n), dtype=np.complex128)
        starts_s = [0, 4]
        starts_f = [0, 8]
        for i in range(2):
            for j in range(2):
                blk = m[starts_s[i] : starts_s[i] + 4, starts_s[j] : starts_s[j] + 4]
                out[starts_f[i] : starts_f[i] + 4, starts_f[j] : starts_f[j] + 4] = blk
                out[starts_f[i] + 4 : starts_f[i] + 8, starts_f[j] + 4 : starts_f[j] + 8] = blk
        return out

    H_blocks = {
        (0, 0, 0): _lift(h0_sp),
        (1, 0, 0): _lift(hx_sp),
        (-1, 0, 0): _lift(hx_sp.conj().T),
        (0, 1, 0): _lift(hy_sp),
        (0, -1, 0): _lift(hy_sp.conj().T),
    }
    S_blocks_full = {
        (0, 0, 0): np.eye(n, dtype=np.complex128),
        (1, 0, 0): _lift(sx_sp),
        (-1, 0, 0): _lift(sx_sp.T),
        (0, 1, 0): _lift(sy_sp),
        (0, -1, 0): _lift(sy_sp.T),
    }
    S_blocks_undoubled = {
        (0, 0, 0): np.eye(n_spat, dtype=np.complex128),
        (1, 0, 0): sx_sp.astype(np.complex128),
        (-1, 0, 0): sx_sp.T.astype(np.complex128),
        (0, 1, 0): sy_sp.astype(np.complex128),
        (0, -1, 0): sy_sp.T.astype(np.complex128),
    }

    a, c = 3.0, 20.0
    poscar = "\n".join([
        "Si2 2D test cell",
        "1.0",
        f"  {a} 0.0 0.0",
        f"  0.0 {a} 0.0",
        f"  0.0 0.0 {c}",
        "Si",
        "2",
        "Cartesian",
        "  0.0 0.0 7.0",
        "  1.5 1.5 7.0",
    ])
    (p / "POSCAR").write_text(poscar + "\n", encoding="utf-8")

    # Compute Fermi energy cleanly inside gap
    lower, upper = -np.inf, np.inf
    for kx in np.linspace(0, 1, 9):
        for ky in np.linspace(0, 1, 9):
            k = np.array([kx, ky, 0.0])
            hk = sum(np.exp(2j * np.pi * (k @ np.array(r))) * m for r, m in H_blocks.items())
            sk = sum(np.exp(2j * np.pi * (k @ np.array(r))) * m for r, m in S_blocks_full.items())
            l, v = np.linalg.eigh(sk)
            x = v @ np.diag(l ** -0.5) @ v.conj().T
            e = np.linalg.eigvalsh(x @ (0.5 * (hk + hk.conj().T)) @ x)
            idx_v = 7 if spinful else 3
            lower, upper = max(lower, e[idx_v]), min(upper, e[idx_v + 1])
    ef = float(0.5 * (lower + upper))

    (p / "info.json").write_text(
        json.dumps(
            {
                "atoms_quantity": 2,
                "orbits_quantity": n_spat,
                "spinful": spinful,
                "orthogonal_basis": False,
                "fermi_energy_eV": ef,
                "n_valence": 16 if spinful else 8,
                "elements_orbital_map": {"Si": [0, 1]},
            }
        ),
        encoding="utf-8",
    )

    _pack_v1_csr(p / "hamiltonian.h5", H_blocks, counts)
    if spinful and not pre_doubled_overlap:
        _pack_v1_csr(p / "overlap.h5", S_blocks_undoubled, orb_counts)
    else:
        _pack_v1_csr(p / "overlap.h5", S_blocks_full, counts)

    if include_position_matrix:
        # <phi_mu,0 | r_a | phi_nu,R> consistent with orbital centers at (0,0,7) and (1.5,1.5,7)
        orb_xyz_sp = np.array([[0.0] * 4 + [1.5] * 4, [0.0] * 4 + [1.5] * 4, [7.0] * 8], dtype=np.complex128)
        pos_blocks = tuple(
            {r: np.diag(orb_xyz_sp[ax]) if r == (0, 0, 0) else np.zeros((n_spat, n_spat), dtype=np.complex128) for r in S_blocks_undoubled}
            for ax in range(3)
        )
        _pack_v1_csr(p / "position_matrix.h5", S_blocks_undoubled, orb_counts, position_blocks=pos_blocks)

    return p
