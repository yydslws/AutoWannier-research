"""Write a tiny synthetic DeepH-pack (v1) model for end-to-end CLI tests.

Two carbon-like atoms with an s and a p shell each (8 orbitals) on a square lattice with
vacuum along z, nearest-cell hoppings and a non-orthogonal overlap. Bands 4|5
are separated by a gap so `n_valence = 8` puts Ef inside it.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def _write_deeph_pack_h5(path: Path, blocks: dict, counts: list[int], collinear: bool, is_overlap: bool) -> None:
    starts = [0, counts[0]]
    atom_pairs = []
    chunk_shapes = []
    chunk_boundaries = [0]
    entries_list = []

    for r in sorted(blocks.keys()):
        m = blocks[r]
        for i in range(2):
            for j in range(2):
                b = m[starts[i] : starts[i] + counts[i], starts[j] : starts[j] + counts[j]]
                if collinear and not is_overlap:
                    z = np.zeros_like(b)
                    shift = 0.2 * np.eye(len(b)) if (r == (0, 0, 0) and i == j) else 0 * b
                    b = np.block([[b, z], [z, b + shift]])
                nr, nc = b.shape
                atom_pairs.append([r[0], r[1], r[2], i, j])
                chunk_shapes.append([nr, nc])
                flat = np.asarray(b, dtype=np.complex128).ravel(order="C")
                entries_list.append(flat)
                chunk_boundaries.append(chunk_boundaries[-1] + flat.size)

    with h5py.File(path, "w") as f:
        # Written in Python row-major (n_blocks, 5) / (n_blocks, 2), read by Julia HDF5 as (5, n_blocks) / (2, n_blocks).
        f.create_dataset("atom_pairs", data=np.asarray(atom_pairs, dtype=np.int64))
        f.create_dataset("chunk_shapes", data=np.asarray(chunk_shapes, dtype=np.int64))
        f.create_dataset("chunk_boundaries", data=np.asarray(chunk_boundaries, dtype=np.int64))
        f.create_dataset("entries", data=np.concatenate(entries_list))


def write(path, seed=20261208, collinear=False):
    """collinear=True writes a spinful DeepH-pack input whose spin channels never couple
    (down channel shifted by 0.2 eV), the layout of a collinear magnet."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    counts = [4, 4]
    n = sum(counts)
    onsite = np.diag([-6.0, -5.0, -4.5, -4.0, 1.0, 1.5, 2.0, 2.5])
    h0 = onsite + 0.05 * (lambda a: a + a.conj().T)(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    hx = 0.3 * (rng.normal(size=(n, n)) + 0.3j * rng.normal(size=(n, n)))
    hy = 0.3 * (rng.normal(size=(n, n)) + 0.3j * rng.normal(size=(n, n)))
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
        (0, 0, 0): np.eye(n, dtype=complex),
        (1, 0, 0): sx + 0j,
        (-1, 0, 0): sx.T + 0j,
        (0, 1, 0): sy + 0j,
        (0, -1, 0): sy.T + 0j,
    }
    _write_deeph_pack_h5(path / "hamiltonian.h5", hopping, counts, collinear=collinear, is_overlap=False)
    _write_deeph_pack_h5(path / "overlap.h5", overlap, counts, collinear=collinear, is_overlap=True)

    a, c = 3.0, 20.0
    poscar = "\n".join([
        "Synthetic DeepH-pack test model",
        "1.0",
        f"  {a:.8f}  0.00000000  0.00000000",
        f"  0.00000000  {a:.8f}  0.00000000",
        f"  0.00000000  0.00000000  {c:.8f}",
        "C",
        "2",
        "Cartesian",
        "  0.00000000  0.00000000  7.00000000",
        "  1.50000000  1.50000000  7.00000000",
        "",
    ])
    (path / "POSCAR").write_text(poscar, encoding="utf-8")

    lower, upper = -np.inf, np.inf
    for kx in np.linspace(0, 1, 13):
        for ky in np.linspace(0, 1, 13):
            k = np.array([kx, ky, 0.0])
            hk = sum(np.exp(2j * np.pi * k @ np.array(r)) * m for r, m in hopping.items())
            sk = sum(np.exp(2j * np.pi * k @ np.array(r)) * m for r, m in overlap.items())
            l, v = np.linalg.eigh(sk)
            x = v @ np.diag(l**-0.5) @ v.conj().T
            e = np.linalg.eigvalsh(x @ ((hk + hk.conj().T) / 2) @ x)
            lower, upper = max(lower, e[3]), min(upper, e[4])
    if not lower < upper:
        raise RuntimeError("fixture has no gap between bands 4 and 5")

    info = {
        "atoms_quantity": 2,
        "orbits_quantity": n,
        "orthogonal_basis": False,
        "spinful": bool(collinear),
        "fermi_energy_eV": float((lower + upper) / 2),
        "n_valence": 8,
        "elements_orbital_map": {"C": [0, 1]},
    }
    (path / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    write(sys.argv[1], collinear="--collinear" in sys.argv)
