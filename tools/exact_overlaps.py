"""Exact finite-b AO overlaps I_R(b)_{mu nu} = <phi_mu,0 | exp(-i b.r) | phi_nu,R> from OpenMX PAOs.

The midpoint approximation used by kmesh.get_overlap is accurate near Ef but breaks down for the
high, ill-conditioned AO states (Fe: max singular value of M grows from 1.04 to 2.6 once the
outer window reaches the 18 bands an spd model needs). This tool integrates the two-centre
products numerically (Gauss-Legendre lens quadrature around the bond, OpenMX four-point radial
interpolation), adapted from the archived 2D exact_pao.py, for arbitrary 3D b-vectors.

Input: a DeepH v0 directory (lat.dat, site_positions.dat, element.dat, orbital_types.dat, overlaps.h5)
or a DeepH v1 directory (POSCAR, info.json, overlap.h5; dock orbital order) and the OpenMX input that
produced it (species -> PAO file). Spinful inputs give the spatial (per-spin-channel) blocks. The b = 0 limit must
reproduce overlaps.h5 (atol 2e-5 by default, rtol 1e-3) or the tool refuses to write a result.
Coordinates: Angstrom in / out; radial grids are Bohr internally.

Usage: python exact_overlaps.py DEEPH_V0_DIR OPENMX_DAT BVECS_JSON OUT_H5 [--quality 100 60 32] [--workers N]
BVECS_JSON: list of Cartesian b-vectors in 1/Angstrom.
"""
import argparse, ast, json, os, re, sys, time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import numpy as np
import numpy.polynomial.legendre as leg

BOHR = 0.529177210903
SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
           "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()


class OpenMXRadial:
    """OpenMX's four-point Hermite radial interpolation (same as the archived implementation)."""
    def __init__(self, g, v):
        self.g, self.v = g, v

    def __call__(self, r):
        g, v = self.g, self.v
        m = np.clip(np.searchsorted(g, r, side="left"), 2, len(g) - 2)
        h1 = g[m - 1] - g[m - 2]; h2 = g[m] - g[m - 1]; h3 = g[m + 1] - g[m]
        f1 = v[m - 2]; f2 = v[m - 1]; f3 = v[m]; f4 = v[m + 1]
        g1 = (f3 - f2) * (h1 / h2 / (h1 + h2))[:, None] + (f2 - f1) * (h2 / h1 / (h1 + h2))[:, None]
        g2 = (f4 - f3) * (h2 / h3 / (h2 + h3))[:, None] + (f3 - f2) * (h3 / h2 / (h2 + h3))[:, None]
        t = ((r - g[m - 1]) / h2)[:, None]; h = h2[:, None]
        return ((2 * t**3 - 3 * t * t + 1) * f2 + (t**3 - 2 * t * t + t) * h * g1
                + (-2 * t**3 + 3 * t * t) * f3 + (t**3 - t * t) * h * g2)


def angular(l, x, y, z):
    """OpenMX real spherical harmonics, OpenMX/DeepH-v0 ordering."""
    if l == 0:
        return np.ones((len(x), 1)) / np.sqrt(4 * np.pi)
    if l == 1:
        return np.sqrt(3 / (4 * np.pi)) * np.c_[x, y, z]
    if l == 2:
        return np.c_[np.sqrt(5 / (16 * np.pi)) * (3 * z * z - 1), np.sqrt(15 / (16 * np.pi)) * (x * x - y * y),
                     np.sqrt(15 / (4 * np.pi)) * x * y, np.sqrt(15 / (4 * np.pi)) * x * z,
                     np.sqrt(15 / (4 * np.pi)) * y * z]
    if l == 3:
        # OpenMX order: z(5z^2-3), x(5z^2-1), y(5z^2-1), z(x^2-y^2), xyz, x(x^2-3y^2), y(3x^2-y^2)
        c0 = np.sqrt(7 / (16 * np.pi)); c1 = np.sqrt(21 / (32 * np.pi)); c2 = np.sqrt(105 / (16 * np.pi))
        c3 = np.sqrt(105 / (4 * np.pi)); c4 = np.sqrt(35 / (32 * np.pi))
        return np.c_[c0 * z * (5 * z * z - 3), c1 * x * (5 * z * z - 1), c1 * y * (5 * z * z - 1),
                     c2 * z * (x * x - y * y), c3 * x * y * z, c4 * x * (x * x - 3 * y * y), c4 * y * (3 * x * x - y * y)]
    raise ValueError(f"l={l} not supported")


def load_pao(path, counts):
    text = Path(path).read_text()
    out = []
    for l, nmul in enumerate(counts):
        if nmul == 0:
            continue
        block = text.split(f"<pseudo.atomic.orbitals.L={l}\n")[1].split(f"pseudo.atomic.orbitals.L={l}>")[0]
        x = np.loadtxt(block.splitlines())
        out.append((l, x[:, 1], OpenMXRadial(x[:, 1], x[:, 2:2 + nmul]), nmul))
    return out


def species_pao(openmx_dat):
    text = Path(openmx_dat).read_text()
    data_path = re.search(r"^\s*DATA\.PATH\s+(\S+)", text, re.M | re.I).group(1)
    block = re.search(r"<Definition\.of\.Atomic\.Species(.*?)Definition\.of\.Atomic\.Species>", text, re.S | re.I).group(1)
    table = {}
    for line in block.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            table[parts[0]] = Path(data_path) / "PAO" / (parts[1].split("-")[0] + ".pao")
    return table


def openmx_to_wiki(l):
    """DeepH-dock BASIS_TRANS_OPENMX2WIKI: v1 orbital k of a shell is OpenMX orbital perm[k]."""
    if l == 0:
        return np.array([0])
    if l == 1:
        return np.array([1, 2, 0])
    if l == 2:
        return np.array([2, 4, 0, 3, 1])
    return np.concatenate([np.arange(2 * l, -1, -2), np.arange(1, 2 * l, 2)])


def read_v0(pre):
    lat = np.loadtxt(pre / "lat.dat")
    pos = np.loadtxt(pre / "site_positions.dat", ndmin=2).T
    elements = [SYMBOLS[int(round(float(z)))] for z in np.atleast_1d(np.loadtxt(pre / "element.dat"))]
    types = [list(map(int, line.split())) for line in (pre / "orbital_types.dat").read_text().splitlines() if line.strip()]
    with h5py.File(pre / "overlaps.h5") as f:
        refs = {tuple(ast.literal_eval(k)): f[k][:] for k in f}
    return lat, pos, elements, types, refs, None


def read_v1(pre):
    lines = (pre / "POSCAR").read_text().splitlines()
    scale = float(lines[1].split()[0])
    lat_rows = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)])
    if scale < 0:
        scale = (-scale / abs(np.linalg.det(lat_rows))) ** (1 / 3)
    lat = (lat_rows * scale).T
    species, amounts = lines[5].split(), [int(x) for x in lines[6].split()]
    mode = 8 if lines[7].strip().lower().startswith("s") else 7
    n_at = sum(amounts)
    coords = np.array([[float(x) for x in lines[mode + 1 + i].split()[:3]] for i in range(n_at)])
    pos = (lat @ coords.T).T if lines[mode].strip().lower().startswith("d") else coords * scale  # (n_atoms, 3)
    elements = [el for el, m in zip(species, amounts) for _ in range(m)]
    info = json.loads((pre / "info.json").read_text())
    types = [list(info["elements_orbital_map"][el]) for el in elements]
    counts = [sum(2 * l + 1 for l in tt) for tt in types]
    refs = {}
    with h5py.File(pre / "overlap.h5") as f:
        pairs, bounds, shapes, entries = f["atom_pairs"][:], f["chunk_boundaries"][:], f["chunk_shapes"][:], f["entries"][:]
    for p, (a, b), (r0, r1) in zip(pairs, shapes, zip(bounds[:-1], bounds[1:])):
        i, j = int(p[3]), int(p[4])
        blk = np.asarray(entries[r0:r1]).reshape(int(a), int(b))
        refs[(int(p[0]), int(p[1]), int(p[2]), i + 1, j + 1)] = blk[:counts[i], :counts[j]].real
    perms = []
    for tt in types:
        off, idx = 0, []
        for l in tt:
            idx.extend(openmx_to_wiki(l) + off)
            off += 2 * l + 1
        perms.append(np.array(idx))
    return lat, pos, elements, types, refs, perms


G = {}  # worker globals


def init_worker(state):
    G.update(state)


def orbitals(points, atom):
    r = np.linalg.norm(points, axis=1); rr = np.maximum(r, 1e-30)
    x, y, z = (points / rr[:, None]).T
    cols = []
    for l, grid, interp, nmul in G["rad"][atom]:
        v = interp(np.clip(r, grid[0], grid[-1]))
        v[r > grid[-1]] = 0.0
        ang = angular(l, x, y, z)
        for j in range(nmul):
            cols.append(v[:, j, None] * ang)
    return np.concatenate(cols, axis=1)


def nodes(d, rc, nz, nrho, nphi):
    dist = np.linalg.norm(d)
    if dist >= 2 * rc:
        return np.empty((0, 3)), np.empty(0)
    axis = d / dist if dist > 1e-12 else np.array([0.0, 0.0, 1.0])
    aux = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, aux); u /= np.linalg.norm(u); v = np.cross(axis, u)
    g, w = leg.leggauss(nz); height = rc - dist / 2; zz = g * height; wz = w * height
    g, w = leg.leggauss(nrho); tmax = np.maximum(0, rc**2 - (np.abs(zz) + dist / 2) ** 2)
    tt = (g[None, :] + 1) * tmax[:, None] / 2; wt = w[None, :] * tmax[:, None] / 4
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    dirs = np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v
    xyz = (zz[:, None, None, None] * axis + np.sqrt(tt)[:, :, None, None] * dirs[None, None, :, :]).reshape(-1, 3)
    weight = np.broadcast_to((wz[:, None] * wt)[:, :, None] * 2 * np.pi / nphi, (nz, nrho, nphi)).reshape(-1)
    return xyz, weight


def block(task):
    """All b for one (R, i, j): returns (key, array[nb+4, ni, nj]); index 0 is b = 0, 1..nb the b-vectors,
    nb+1..nb+3 the position matrix <phi_i,0| r_a |phi_j,R> (absolute r, Angstrom)."""
    key = task
    r = np.array(key[:3]); i, j = key[3] - 1, key[4] - 1
    pos, lat, bs = G["pos"], G["lat"], G["bs"]
    d = pos[j] + lat @ r - pos[i]
    rc = G["cut"][i] + G["cut"][j]
    # On-site blocks (few, but with the sharpest integrands: hard PAOs such as Cu6.0H) get a finer grid.
    q = G["quality"] if np.linalg.norm(d) > 1e-8 else tuple(max(a, b) for a, b in zip(G["quality"], (300, 160, 64)))
    x, w = nodes(d, max(G["cut"][i], G["cut"][j]) + 0.5, *q)
    ni, nj = G["counts"][i], G["counts"][j]
    out = np.zeros((len(bs) + 4, ni, nj), complex)
    if not len(w):
        return key, out
    left = orbitals(x + d / 2, i); right = orbitals(x - d / 2, j)
    out[0] = left.T @ (w[:, None] * right)
    centre = pos[i] + d / 2
    for q, b in enumerate(bs):
        out[q + 1] = left.T @ ((w * np.exp(-1j * (x @ b)))[:, None] * right) * np.exp(-1j * (b @ centre))
    for a in range(3):
        out[len(bs) + 1 + a] = left.T @ ((w * (x[:, a] + centre[a]))[:, None] * right) * BOHR
    return key, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deeph"); ap.add_argument("openmx_dat"); ap.add_argument("bvecs"); ap.add_argument("out")
    ap.add_argument("--quality", type=int, nargs=3, default=[100, 60, 32])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--atol", type=float, default=2e-5, help="b=0 audit absolute tolerance (with rtol 1e-3)")
    a = ap.parse_args()
    pre = Path(a.deeph)
    lat, pos, elements, types, refs, perms = read_v1(pre) if (pre / "POSCAR").exists() and (pre / "overlap.h5").exists() else read_v0(pre)
    lat = lat / BOHR; pos = pos / BOHR
    paos = species_pao(a.openmx_dat)
    rad = [load_pao(paos[el], [tt.count(l) for l in range(max(tt) + 1)]) for el, tt in zip(elements, types)]
    cut = [max(g[-1] for _, g, _, _ in rr) for rr in rad]
    counts = [sum(2 * l + 1 for l in tt) for tt in types]
    off = np.r_[0, np.cumsum(counts)]
    bs_ang = np.array(json.loads(Path(a.bvecs).read_text()), dtype=float).reshape(-1, 3)
    bs = bs_ang * BOHR
    keys = sorted(refs)
    state = dict(pos=pos, lat=lat, bs=bs, rad=rad, cut=cut, counts=counts, quality=tuple(a.quality))
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(state,)) as pool:
        results = dict(pool.map(block, keys, chunksize=max(1, len(keys) // (4 * a.workers))))
    if perms is not None:  # DeepH v1 (dock "wiki") orbital order
        results = {k: v[:, perms[k[3] - 1], :][:, :, perms[k[4] - 1]] for k, v in results.items()}
    worst = 0.0; worst_info = None
    for k in keys:
        s = refs[k]; diff = results[k][0].real - s
        ratio = np.abs(diff) / (a.atol + 1e-3 * np.abs(s))
        if float(ratio.max()) > worst:
            worst = float(ratio.max()); ij = np.unravel_index(int(ratio.argmax()), ratio.shape)
            worst_info = dict(key=list(k), elem=[int(ij[0]), int(ij[1])], ref=float(s[ij]), got=float(results[k][0].real[ij]),
                              max_abs_block=float(np.abs(diff).max()))
    report = dict(blocks=len(keys), b_vectors=len(bs), quality=a.quality, seconds=round(time.time() - t0, 1),
                  b0_mixed_tolerance_ratio=worst, b0_passed=worst < 1.0, b0_worst=worst_info, elements=elements, counts=counts,
                  pao_files={el: str(paos[el]) for el in set(elements)})
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=2))
    report["b0_atol"] = a.atol
    print(json.dumps(report), flush=True)
    if worst >= 1.0:
        sys.exit("b=0 PAO audit failed: integrals do not reproduce overlaps.h5 (check PAO files / quadrature)")
    rs = sorted(set(k[:3] for k in keys)); rmap = {r: n for n, r in enumerate(rs)}
    data = np.zeros((len(bs), len(rs), off[-1], off[-1]), complex)
    X = np.zeros((3, len(rs), off[-1], off[-1]))
    for k in keys:
        i, j = k[3] - 1, k[4] - 1
        data[:, rmap[k[:3]], off[i]:off[i + 1], off[j]:off[j + 1]] = results[k][1:len(bs) + 1]
        X[:, rmap[k[:3]], off[i]:off[i + 1], off[j]:off[j + 1]] = results[k][len(bs) + 1:].real
    with h5py.File(a.out, "w") as f:
        f["R"] = np.array(rs, dtype=np.int64); f["b"] = bs_ang
        f["I_re"] = data.real; f["I_im"] = data.imag
        f["X"] = X
        f["report_json"] = json.dumps(report)


if __name__ == "__main__":
    main()
