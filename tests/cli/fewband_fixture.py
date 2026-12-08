"""Write a tiny spinless DeepH (legacy layout) model for end-to-end CLI tests.

Two atoms with an s and a p shell each (8 orbitals) on a square lattice with
vacuum along z, nearest-cell hoppings and a non-orthogonal overlap. Bands 4|5
are separated by a gap so `n_valence = 8` puts Ef inside it.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def write(path, seed=20261208, collinear=False):
    """collinear=True writes a spinful input whose spin channels never couple
    (down channel shifted by 0.2 eV), the layout of a collinear magnet."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    counts = [4, 4]
    n = sum(counts)
    starts = [0, 4]
    onsite = np.diag([-6.0, -5.0, -4.5, -4.0, 1.0, 1.5, 2.0, 2.5])
    h0 = onsite + 0.05*(lambda a: a + a.conj().T)(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))
    hx = 0.3*(rng.normal(size=(n, n)) + 0.3j*rng.normal(size=(n, n)))
    hy = 0.3*(rng.normal(size=(n, n)) + 0.3j*rng.normal(size=(n, n)))
    sx = 0.02*rng.normal(size=(n, n))
    sy = 0.02*rng.normal(size=(n, n))
    hopping = {(0, 0, 0): h0, (1, 0, 0): hx, (-1, 0, 0): hx.conj().T,
               (0, 1, 0): hy, (0, -1, 0): hy.conj().T}
    overlap = {(0, 0, 0): np.eye(n, dtype=complex), (1, 0, 0): sx+0j, (-1, 0, 0): sx.T+0j,
               (0, 1, 0): sy+0j, (0, -1, 0): sy.T+0j}
    for name, blocks in (("hamiltonians.h5", hopping), ("overlaps.h5", overlap)):
        with h5py.File(path/name, "w") as f:
            for r, m in blocks.items():
                for i in range(2):
                    for j in range(2):
                        key = "[%d,%d,%d,%d,%d]" % (*r, i+1, j+1)
                        b = m[starts[i]:starts[i]+counts[i], starts[j]:starts[j]+counts[j]]
                        if collinear and name == "hamiltonians.h5":
                            z = np.zeros_like(b)
                            shift = 0.2*np.eye(len(b)) if (r == (0, 0, 0) and i == j) else 0*b
                            b = np.block([[b, z], [z, b + shift]])
                        f[key] = b
    a, c = 3.0, 20.0
    (path/"orbital_types.dat").write_text("0 1\n0 1\n")
    np.savetxt(path/"rlat.dat", np.diag([2*np.pi/a, 2*np.pi/a, 2*np.pi/c]))
    np.savetxt(path/"site_positions.dat", np.array([[0.0, 1.5], [0.0, 1.5], [7.0, 7.0]]))  # off c/2: avoids M = -I on the Im ln branch cut along z
    lower, upper = -np.inf, np.inf
    for kx in np.linspace(0, 1, 13):
        for ky in np.linspace(0, 1, 13):
            k = np.array([kx, ky, 0.0])
            hk = sum(np.exp(2j*np.pi*k @ np.array(r))*m for r, m in hopping.items())
            sk = sum(np.exp(2j*np.pi*k @ np.array(r))*m for r, m in overlap.items())
            l, v = np.linalg.eigh(sk)
            x = v @ np.diag(l**-0.5) @ v.conj().T
            e = np.linalg.eigvalsh(x @ ((hk+hk.conj().T)/2) @ x)
            lower, upper = max(lower, e[3]), min(upper, e[4])
    if not lower < upper:
        raise RuntimeError("fixture has no gap between bands 4 and 5")
    (path/"info.json").write_text(json.dumps({"fermi_level": (lower+upper)/2, "isspinful": collinear,
                                              "n_valence": 8, "isorthogonal": False}))
    return path


if __name__ == "__main__":
    write(sys.argv[1], collinear="--collinear" in sys.argv)
