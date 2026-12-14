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

Usage: python exact_overlaps.py DEEPH_DIR OPENMX_DAT BVECS_JSON OUT_H5
       [--quality 100 60 32] [--workers N] [--format {dense,csr}]
       [--pao-dir DIR] [--orbital-order {auto,openmx,identity,wiki,openmx_to_wiki}]
       [--cache-dir DIR] [--no-cache]
BVECS_JSON: list of Cartesian b-vectors in 1/Angstrom.
"""
import argparse, ast, hashlib, json, os, re, shutil, sys, time
from collections import OrderedDict
from functools import lru_cache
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
MAX_SUPPORTED_L = 4
_PAIR_CACHE_MAXSIZE = 8192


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
    """OpenMX real spherical harmonics (0 <= l <= 4), OpenMX/DeepH-v0 ordering."""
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
    if l == 4:
        # OpenMX g-shell order: m = 0, +1, -1, +2, -2, +3, -3, +4, -4 (Condon-Shortley real harmonics)
        c0 = 3.0 / (16.0 * np.sqrt(np.pi))
        c1 = 3.0 * np.sqrt(5.0 / (32.0 * np.pi))
        c2 = 3.0 * np.sqrt(5.0 / (64.0 * np.pi))
        c2s = 3.0 * np.sqrt(5.0 / (16.0 * np.pi))
        c3 = 3.0 * np.sqrt(35.0 / (32.0 * np.pi))
        c4 = 3.0 * np.sqrt(35.0 / (256.0 * np.pi))
        c4s = 3.0 * np.sqrt(35.0 / (16.0 * np.pi))
        x2, y2, z2 = x * x, y * y, z * z
        return np.c_[
            c0 * (35.0 * z2 * z2 - 30.0 * z2 + 3.0),
            c1 * x * z * (7.0 * z2 - 3.0),
            c1 * y * z * (7.0 * z2 - 3.0),
            c2 * (x2 - y2) * (7.0 * z2 - 1.0),
            c2s * x * y * (7.0 * z2 - 1.0),
            c3 * x * z * (x2 - 3.0 * y2),
            c3 * y * z * (3.0 * x2 - y2),
            c4 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2),
            c4s * x * y * (x2 - y2),
        ]
    raise ValueError(f"angular momentum l={l} not supported (supported: 0 <= l <= {MAX_SUPPORTED_L})")


def load_pao(path, counts):
    text = Path(path).read_text()
    out = []
    for l, nmul in enumerate(counts):
        if nmul == 0:
            continue
        if l > MAX_SUPPORTED_L:
            raise ValueError(f"angular momentum l={l} not supported (supported: 0 <= l <= {MAX_SUPPORTED_L})")
        m = re.search(
            rf"<pseudo\.atomic\.orbitals\.L={l}[ \t]*\r?\n(.*?)\r?\npseudo\.atomic\.orbitals\.L={l}>",
            text,
            re.S,
        )
        if m is None:
            raise ValueError(f"Missing <pseudo.atomic.orbitals.L={l} block in {path}")
        x = np.loadtxt(m.group(1).splitlines())
        out.append((l, x[:, 1], OpenMXRadial(x[:, 1], x[:, 2:2 + nmul]), nmul))
    return out


def _split_search_dirs(spec):
    if not spec:
        return []
    return [Path(p).expanduser() for p in str(spec).split(os.pathsep) if p.strip()]


def _resolve_pao_file(fname, *, explicit_dirs, data_path, env_dirs, openmx_dir):
    # Explicit --pao-dir overrides when the file is found there.
    for d in explicit_dirs:
        for cand in (d / fname, d / "PAO" / fname):
            if cand.is_file():
                return cand
    # DATA.PATH inside openmx.dat.
    if data_path:
        dp = Path(data_path).expanduser()
        for cand in (dp / "PAO" / fname, dp / fname):
            if cand.is_file():
                return cand
    # AW_PAO_DIR environment fallback.
    for d in env_dirs:
        for cand in (d / fname, d / "PAO" / fname):
            if cand.is_file():
                return cand
    # Local relative fallback next to openmx.dat.
    for cand in (openmx_dir / "PAO" / fname, openmx_dir / fname):
        if cand.is_file():
            return cand
    # Nothing exists on disk yet: preserve deterministic path representation.
    if explicit_dirs:
        return explicit_dirs[0] / fname
    if data_path:
        return Path(data_path) / "PAO" / fname
    if env_dirs:
        return env_dirs[0] / fname
    raise FileNotFoundError(
        f"Cannot resolve PAO file '{fname}': DATA.PATH missing/unreachable and AW_PAO_DIR / --pao-dir not found"
    )


def species_pao(openmx_dat, pao_dir=None):
    openmx_path = Path(openmx_dat)
    explicit_dirs = _split_search_dirs(pao_dir)
    env_dirs = _split_search_dirs(os.environ.get("AW_PAO_DIR", ""))
    if openmx_path.suffix.lower() == ".json":
        raw_map = json.loads(openmx_path.read_text())
        openmx_dir = openmx_path.resolve().parent
        table = {}
        for el, spec in raw_map.items():
            fname = spec if str(spec).endswith(".pao") else str(spec).split("-")[0] + ".pao"
            table[el] = _resolve_pao_file(
                fname,
                explicit_dirs=explicit_dirs,
                data_path=None,
                env_dirs=env_dirs,
                openmx_dir=openmx_dir,
            )
        return table
    text = openmx_path.read_text()
    m_data = re.search(r"^\s*DATA\.PATH\s+(\S+)", text, re.M | re.I)
    data_path = m_data.group(1) if m_data else None
    m_block = re.search(r"<Definition\.of\.Atomic\.Species(.*?)Definition\.of\.Atomic\.Species>", text, re.S | re.I)
    if m_block is None:
        raise ValueError(f"Missing <Definition.of.Atomic.Species> block in {openmx_dat}")
    explicit_dirs = _split_search_dirs(pao_dir)
    env_dirs = _split_search_dirs(os.environ.get("AW_PAO_DIR", ""))
    openmx_dir = openmx_path.resolve().parent
    table = {}
    for line in m_block.group(1).strip().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            fname = parts[1].split("-")[0] + ".pao"
            table[parts[0]] = _resolve_pao_file(
                fname,
                explicit_dirs=explicit_dirs,
                data_path=data_path,
                env_dirs=env_dirs,
                openmx_dir=openmx_dir,
            )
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


def identity_order(l):
    """Identity orbital permutation for shells already in OpenMX ordering."""
    return np.arange(2 * l + 1, dtype=int)


ORBITAL_ORDER_REGISTRY = {
    "openmx_to_wiki": openmx_to_wiki,
    "wiki": openmx_to_wiki,
    "identity": identity_order,
    "openmx": identity_order,
}


def get_orbital_permutation(order_name, l):
    key = str(order_name).strip().lower()
    if key not in ORBITAL_ORDER_REGISTRY:
        raise ValueError(
            f"Unknown orbital order '{order_name}'. Supported: {sorted(ORBITAL_ORDER_REGISTRY)}"
        )
    return np.asarray(ORBITAL_ORDER_REGISTRY[key](l), dtype=int)


def build_atom_permutations(types, order_name):
    key = str(order_name).strip().lower()
    if key not in ORBITAL_ORDER_REGISTRY:
        raise ValueError(
            f"Unknown orbital order '{order_name}'. Supported: {sorted(ORBITAL_ORDER_REGISTRY)}"
        )
    if key in ("identity", "openmx"):
        return None
    perms = []
    for tt in types:
        off, idx = 0, []
        for l in tt:
            idx.extend(get_orbital_permutation(key, l) + off)
            off += 2 * l + 1
        perms.append(np.array(idx, dtype=int))
    return perms


def normalize_site_positions(raw, n_atoms, *, lat=None, refs=None):
    """Normalize site_positions.dat from either (3, n_atoms) or (n_atoms, 3) to (n_atoms, 3)."""
    arr = np.atleast_2d(np.asarray(raw, dtype=float))
    if n_atoms != 3:
        if arr.shape == (3, n_atoms):
            return arr.T.copy()
        if arr.shape == (n_atoms, 3):
            return arr.copy()
        raise ValueError(f"site_positions shape {arr.shape} incompatible with n_atoms={n_atoms}")
    if arr.shape != (3, 3):
        raise ValueError(f"site_positions shape {arr.shape} incompatible with n_atoms=3")

    pos_col = arr.T.copy()  # DeepH v0 canonical (3, n_atoms)
    pos_row = arr.copy()    # Alternative (n_atoms, 3)
    if lat is not None and refs:
        lat_arr = np.asarray(lat, dtype=float)
        scores = []
        for cand in (pos_col, pos_row):
            weighted_d = 0.0
            max_d = 0.0
            nontrivial = 0
            for k, blk in refs.items():
                rx, ry, rz, i1, j1 = k
                if i1 == j1 and rx == 0 and ry == 0 and rz == 0:
                    continue
                norm_blk = float(np.linalg.norm(blk))
                if norm_blk <= 1e-8:
                    continue
                d = float(np.linalg.norm(cand[j1 - 1] + lat_arr @ np.array([rx, ry, rz], dtype=float) - cand[i1 - 1]))
                weighted_d += norm_blk * d
                max_d = max(max_d, d)
                nontrivial += 1
            scores.append((nontrivial, weighted_d, max_d))
        (n_col, w_col, m_col), (n_row, w_row, m_row) = scores
        if n_row > 0 and ((w_row < w_col - 1e-6 and m_row <= m_col + 1e-6) or (m_row < m_col - 1e-6 and w_row <= w_col + 1e-6)):
            return pos_row
    return pos_col


def _parse_elements(element_path):
    raw = [ln.strip() for ln in Path(element_path).read_text().splitlines() if ln.strip()]
    out = []
    for tok in raw:
        if re.match(r"^-?\d+(\.\d+)?$", tok):
            out.append(SYMBOLS[int(round(float(tok)))])
        else:
            out.append(tok)
    return out


def read_v0(pre):
    lat = np.loadtxt(pre / "lat.dat")
    elements = _parse_elements(pre / "element.dat")
    types = [list(map(int, line.split())) for line in (pre / "orbital_types.dat").read_text().splitlines() if line.strip()]
    with h5py.File(pre / "overlaps.h5", "r") as f:
        refs = {tuple(ast.literal_eval(k)): f[k][:] for k in f}
    pos = normalize_site_positions(np.loadtxt(pre / "site_positions.dat", ndmin=2), len(elements), lat=lat, refs=refs)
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
    ov_path = pre / "overlap.h5"
    if ov_path.exists():
        with h5py.File(ov_path, "r") as f:
            pairs, bounds, shapes, entries = f["atom_pairs"][:], f["chunk_boundaries"][:], f["chunk_shapes"][:], f["entries"][:]
        if pairs.ndim == 2 and pairs.shape[0] == 5 and pairs.shape[1] != 5:
            pairs = pairs.T
        if shapes.ndim == 2 and shapes.shape == (2, len(pairs)) and shapes.shape != (len(pairs), 2):
            shapes = shapes.T
        for p, (a, b), (r0, r1) in zip(pairs, shapes, zip(bounds[:-1], bounds[1:])):
            i, j = int(p[3]), int(p[4])
            blk = np.asarray(entries[r0:r1]).reshape(int(a), int(b))
            refs[(int(p[0]), int(p[1]), int(p[2]), i + 1, j + 1)] = blk[:counts[i], :counts[j]].real
    perms = build_atom_permutations(types, "openmx_to_wiki")
    return lat, pos, elements, types, refs, perms


def enumerate_geometry_pairs(lat_bohr, pos_bohr, cut_bohr):
    """Enumerate all overlapping (R1, R2, R3, i+1, j+1) pairs with ||pos[j] + lat@R - pos[i]|| < cut[i] + cut[j].

    Uses periodic cell bounding + scipy.spatial.cKDTree for O(N log N) scaling on large supercells.
    """
    from scipy.spatial import cKDTree

    n_atoms = len(pos_bohr)
    max_rc = float(max(cut_bohr)) if n_atoms else 0.0
    max_dist = 2.0 * max_rc
    if n_atoms == 0 or max_dist <= 0.0:
        return []
    # Bound integer lattice shifts R using inverse lattice row norms (exact reciprocal bounding)
    inv_lat = np.linalg.inv(lat_bohr)  # rows = g_a / 2pi; |R_a| <= |inv_lat[a,:]| * (max_dist + cell_diam)
    # Include max atom coordinate span inside unit cell
    pos_span = np.ptp(pos_bohr, axis=0)
    diam = float(np.linalg.norm(pos_span))
    bounds = [int(np.ceil(np.linalg.norm(inv_lat[a]) * (max_dist + diam))) for a in range(3)]
    tree_i = cKDTree(pos_bohr)
    keys = []
    for r1 in range(-bounds[0], bounds[0] + 1):
        for r2 in range(-bounds[1], bounds[1] + 1):
            for r3 in range(-bounds[2], bounds[2] + 1):
                shift = lat_bohr @ np.array([r1, r2, r3], dtype=float)
                shifted_j = pos_bohr + shift[None, :]
                tree_j = cKDTree(shifted_j)
                nbrs = tree_i.query_ball_tree(tree_j, r=max_dist)
                for i, js in enumerate(nbrs):
                    if not js:
                        continue
                    pi = pos_bohr[i]
                    ci = cut_bohr[i]
                    for j in js:
                        if float(np.linalg.norm(shifted_j[j] - pi)) < ci + cut_bohr[j] - 1e-12:
                            keys.append((r1, r2, r3, i + 1, j + 1))
    keys.sort()
    return keys


G = {}  # worker globals
_PAIR_CACHE = OrderedDict()


def init_worker(state):
    G.clear()
    G.update(state)
    _PAIR_CACHE.clear()


@lru_cache(maxsize=64)
def _leggauss_cached(n):
    return leg.leggauss(n)


@lru_cache(maxsize=64)
def _phi_trig_cached(nphi):
    phi = (np.arange(nphi) + 0.5) * 2.0 * np.pi / nphi
    return np.cos(phi), np.sin(phi)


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


def nodes(d, rc, nz, nrho, nphi, rc2=None):
    """Gauss-Legendre two-center lens quadrature nodes and weights inside intersection of spheres (rc, rc2)."""
    if isinstance(rc, (tuple, list)):
        r_i, r_j = float(rc[0]), float(rc[1])
    else:
        r_i = float(rc)
        r_j = float(rc) if rc2 is None else float(rc2)
    dist = float(np.linalg.norm(d))
    if dist >= r_i + r_j or r_i <= 0.0 or r_j <= 0.0:
        return np.empty((0, 3)), np.empty(0)
    z_min = max(-0.5 * dist - r_i, 0.5 * dist - r_j)
    z_max = min(-0.5 * dist + r_i, 0.5 * dist + r_j)
    if z_max <= z_min:
        return np.empty((0, 3)), np.empty(0)
    axis = d / dist if dist > 1e-12 else np.array([0.0, 0.0, 1.0])
    aux = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, aux); u /= np.linalg.norm(u); v = np.cross(axis, u)
    gz, wz_base = _leggauss_cached(nz)
    z_mid = 0.5 * (z_min + z_max)
    half_len = 0.5 * (z_max - z_min)
    zz = z_mid + gz * half_len
    wz = wz_base * half_len
    gr, wr_base = _leggauss_cached(nrho)
    tmax = np.maximum(0.0, np.minimum(r_i * r_i - (zz + 0.5 * dist) ** 2, r_j * r_j - (zz - 0.5 * dist) ** 2))
    tt = (gr[None, :] + 1.0) * tmax[:, None] * 0.5
    wt = wr_base[None, :] * tmax[:, None] * 0.25
    cphi, sphi = _phi_trig_cached(nphi)
    dirs = cphi[:, None] * u + sphi[:, None] * v
    xyz = (zz[:, None, None, None] * axis + np.sqrt(tt)[:, :, None, None] * dirs[None, None, :, :]).reshape(-1, 3)
    weight = np.broadcast_to((wz[:, None] * wt)[:, :, None] * 2.0 * np.pi / nphi, (nz, nrho, nphi)).reshape(-1)
    return xyz, weight


_QUAD_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _pair_integrals(i, j, d, q):
    """Compute (or retrieve cached) bond-centered integrals (I0, I_rel(b), X_rel, Q_rel) independent of centre."""
    bs = G["bs"]
    want_q = G.get("quadrupole", False)
    sig = G["species_sig"]
    d_key = (sig[i], sig[j], q, want_q, tuple(np.round(d, 11)))
    cached = _PAIR_CACHE.get(d_key)
    if cached is not None:
        _PAIR_CACHE.move_to_end(d_key)
        return cached

    x, w = nodes(d, G["cut"][i], *q, rc2=G["cut"][j])
    ni, nj = G["counts"][i], G["counts"][j]
    if not len(w):
        q_empty = np.zeros((6, ni, nj)) if want_q else None
        return (np.zeros((ni, nj)), np.zeros((len(bs), ni, nj), dtype=complex), np.zeros((3, ni, nj)), q_empty)

    left = orbitals(x + 0.5 * d, i)
    right = orbitals(x - 0.5 * d, j)
    w_right = w[:, None] * right
    i0 = left.T @ w_right
    i_rel = np.empty((len(bs), ni, nj), dtype=complex)
    for q_idx, b in enumerate(bs):
        i_rel[q_idx] = left.T @ (np.exp(-1j * (x @ b))[:, None] * w_right)
    x_rel = np.empty((3, ni, nj), dtype=float)
    for a in range(3):
        x_rel[a] = left.T @ (x[:, a : a + 1] * w_right)
    q_rel = None
    if want_q:
        q_rel = np.empty((6, ni, nj), dtype=float)
        for idx, (a, b) in enumerate(_QUAD_PAIRS):
            q_rel[idx] = left.T @ ((x[:, a] * x[:, b])[:, None] * w_right)

    res = (i0, i_rel, x_rel, q_rel)
    _PAIR_CACHE[d_key] = res
    if len(_PAIR_CACHE) > _PAIR_CACHE_MAXSIZE:
        _PAIR_CACHE.popitem(last=False)
    return res


def block(task):
    """All b for one (R, i, j): returns (key, array[nb+4(+6), ni, nj]); index 0 is b = 0, 1..nb the b-vectors,
    nb+1..nb+3 the position matrix <phi_i,0| r_a |phi_j,R> [Angstrom], and optional nb+4..nb+9 the symmetric
    quadrupole matrix <phi_i,0| r_a r_b |phi_j,R> [Angstrom^2] in (xx,xy,xz,yy,yz,zz) order."""
    key = task
    r = np.array(key[:3]); i, j = key[3] - 1, key[4] - 1
    pos, lat, bs = G["pos"], G["lat"], G["bs"]
    want_q = G.get("quadrupole", False)
    d = pos[j] + lat @ r - pos[i]
    dist = float(np.linalg.norm(d))
    rc = G["cut"][i] + G["cut"][j]
    ni, nj = G["counts"][i], G["counts"][j]
    n_planes = len(bs) + 4 + (6 if want_q else 0)
    out = np.zeros((n_planes, ni, nj), complex)
    if dist >= rc:
        return key, out
    # On-site blocks (few, but with the sharpest integrands: hard PAOs such as Cu6.0H) get a finer grid.
    q = G["quality"] if dist > 1e-8 else tuple(max(a, b) for a, b in zip(G["quality"], (300, 160, 64)))
    i0, i_rel, x_rel, q_rel = _pair_integrals(i, j, d, q)
    out[0] = i0
    centre = pos[i] + 0.5 * d
    if len(bs):
        out[1 : len(bs) + 1] = i_rel * np.exp(-1j * (bs @ centre))[:, None, None]
    out[len(bs) + 1 : len(bs) + 4] = (x_rel + centre[:, None, None] * i0[None, :, :]) * BOHR
    if want_q:
        bohr2 = BOHR * BOHR
        for idx, (a, b) in enumerate(_QUAD_PAIRS):
            out[len(bs) + 4 + idx] = (
                q_rel[idx] + centre[a] * x_rel[b] + centre[b] * x_rel[a] + (centre[a] * centre[b]) * i0
            ) * bohr2
    return key, out


def _file_fingerprint(path):
    p = Path(path)
    if not p.exists():
        return f"{p}:missing"
    st = p.stat()
    return f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def _compute_cache_key(pre, openmx_dat, paos, bs_ang, quality, atol, fmt, orbital_order_label):
    parts = [
        f"fmt={fmt}",
        f"order={orbital_order_label}",
        f"q={tuple(quality)}",
        f"atol={atol}",
        f"b={np.round(bs_ang, 12).tolist()}",
        f"omx={_file_fingerprint(openmx_dat)}",
    ]
    for name in ("lat.dat", "site_positions.dat", "element.dat", "orbital_types.dat", "overlaps.h5", "POSCAR", "info.json", "overlap.h5"):
        fp = pre / name
        if fp.exists():
            parts.append(f"{name}={_file_fingerprint(fp)}")
    for el in sorted(paos):
        parts.append(f"pao[{el}]={_file_fingerprint(paos[el])}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _set_hdf5_metadata(f, *, fmt, n_ao, quality, orbital_order, order_mapping, b0_passed):
    f.attrs["format"] = fmt
    f.attrs["n_ao"] = int(n_ao)
    f.attrs["bohr_to_angstrom"] = float(BOHR)
    f.attrs["radial_quadrature"] = f"gauss_legendre({quality[0]},{quality[1]},{quality[2]})_hermite4"
    f.attrs["cutoff_mode"] = "sum_of_rc_lens"
    f.attrs["approximation_level"] = "exact_pao_quadrature"
    f.attrs["orbital_order"] = orbital_order
    f.attrs["orbital_order_mapping"] = order_mapping
    f.attrs["quality"] = np.array(quality, dtype=np.int64)
    f.attrs["b0_passed"] = bool(b0_passed)


def _try_restore_cache(cache_h5, out_path, expected_fmt):
    if not cache_h5.is_file():
        return None
    try:
        with h5py.File(cache_h5, "r") as f:
            if f.attrs.get("format") != expected_fmt:
                return None
            if not bool(f.attrs.get("b0_passed", False)):
                return None
            required = {"b", "report_json"}
            if expected_fmt == "csr":
                required |= {"atom_pairs", "chunk_boundaries", "chunk_shapes", "I_entries_re", "I_entries_im", "X_entries"}
            else:
                required |= {"R", "I_re", "I_im", "X"}
            if not required.issubset(f.keys()):
                return None
            raw_rep = f["report_json"][()]
            rep_text = raw_rep.decode("utf-8") if isinstance(raw_rep, (bytes, np.bytes_)) else str(raw_rep)
            report = json.loads(rep_text)
    except Exception:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}.h5")
    shutil.copy2(cache_h5, tmp_out)
    os.replace(tmp_out, out_path)
    out_path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deeph"); ap.add_argument("openmx_dat"); ap.add_argument("bvecs"); ap.add_argument("out")
    ap.add_argument("--quality", type=int, nargs=3, default=[100, 60, 32])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--atol", type=float, default=2e-5, help="b=0 audit absolute tolerance (with rtol 1e-3)")
    ap.add_argument("--format", choices=("dense", "csr"), default="dense",
                    help="Output HDF5 schema: 'dense' (default, kmesh.jl compatible) or 'csr' (DeepH v1 block-sparse)")
    ap.add_argument("--pao-dir", default=None,
                    help="Override/fallback directory (or pathsep-separated dirs) for OpenMX .pao files")
    ap.add_argument("--orbital-order", choices=("auto", "openmx", "identity", "wiki", "openmx_to_wiki"), default="auto",
                    help="Orbital ordering mapping applied to PAO blocks (default: auto -> wiki for v1, openmx for v0)")
    ap.add_argument("--cache-dir", default=None, help="Optional disk cache directory for computed overlap HDF5 files")
    ap.add_argument("--no-cache", action="store_true", help="Disable reading/writing --cache-dir")
    ap.add_argument("--quadrupole", action="store_true",
                    help="Also compute exact PAO second-moment quadrupole blocks Q_{ab}(R) = <phi_i,0|r_a r_b|phi_j,R> [A^2]")
    ap.add_argument("--pure-geometry", action="store_true",
                    help="Enumerate overlapping atom pairs purely from structure geometry & PAO cutoffs (scales to large supercells)")
    a = ap.parse_args()

    pre = Path(a.deeph)
    is_v1 = (pre / "POSCAR").exists() and (pre / "info.json").exists()
    lat, pos, elements, types, refs, _ = read_v1(pre) if is_v1 else read_v0(pre)
    for tt in types:
        for l in tt:
            if l < 0 or l > MAX_SUPPORTED_L:
                raise ValueError(f"Unsupported orbital angular momentum l={l} (supported: 0 <= l <= {MAX_SUPPORTED_L})")

    if a.orbital_order == "auto":
        order_mapping = "openmx_to_wiki" if is_v1 else "identity"
    else:
        order_mapping = a.orbital_order
    orbital_order_label = "wiki" if order_mapping in ("wiki", "openmx_to_wiki") else "openmx"
    perms = build_atom_permutations(types, order_mapping)

    lat = lat / BOHR; pos = pos / BOHR
    paos = species_pao(a.openmx_dat, pao_dir=a.pao_dir)
    if str(a.bvecs).strip().lower() in ("none", "", "[]"):
        bs_ang = np.zeros((0, 3), dtype=float)
    else:
        raw_b = json.loads(Path(a.bvecs).read_text())
        bs_ang = np.array(raw_b, dtype=float).reshape(-1, 3) if len(raw_b) else np.zeros((0, 3), dtype=float)
    bs = bs_ang * BOHR

    out_path = Path(a.out)
    cache_h5 = None
    if a.cache_dir and not a.no_cache:
        cache_dir = Path(a.cache_dir)
        qtag = "_q" if a.quadrupole else ""
        gtag = "_geom" if a.pure_geometry else ""
        ckey = _compute_cache_key(pre, a.openmx_dat, paos, bs_ang, a.quality, a.atol, a.format + qtag + gtag, orbital_order_label)
        cache_h5 = cache_dir / f"exact_pao_{ckey}_{a.format}{qtag}.h5"
        cached_report = _try_restore_cache(cache_h5, out_path, a.format)
        if cached_report is not None:
            cached_report["cache_hit"] = True
            print(json.dumps(cached_report), flush=True)
            return

    pao_loaded = {}
    rad = []
    for el, tt in zip(elements, types):
        counts_l = tuple(tt.count(l) for l in range(max(tt) + 1)) if tt else ()
        ck = (str(paos[el]), counts_l)
        if ck not in pao_loaded:
            pao_loaded[ck] = load_pao(paos[el], counts_l)
        rad.append(pao_loaded[ck])

    cut = [max((g[-1] for _, g, _, _ in rr), default=0.0) for rr in rad]
    counts = [sum(2 * l + 1 for l in tt) for tt in types]
    off = np.r_[0, np.cumsum(counts)]
    n_ao = int(off[-1])
    species_sig = [f"{el}:{','.join(map(str, tt))}" for el, tt in zip(elements, types)]
    if a.pure_geometry or not refs:
        keys = enumerate_geometry_pairs(lat, pos, cut)
    else:
        keys = sorted(refs)
    nb = len(bs)
    state = dict(
        pos=pos, lat=lat, bs=bs, rad=rad, cut=cut, counts=counts,
        species_sig=species_sig, quality=tuple(a.quality), quadrupole=bool(a.quadrupole),
    )

    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}.h5")

    data = None
    X = None
    Q_mat = None
    rs = None
    rmap = None
    h5_csr = None
    ds_ire = ds_iim = ds_x = ds_q = None
    chunk_boundaries = None
    block_index = None

    if a.format == "dense":
        rs = sorted(set(k[:3] for k in keys))
        rmap = {r: n for n, r in enumerate(rs)}
        data = np.zeros((nb, len(rs), n_ao, n_ao), complex)
        X = np.zeros((3, len(rs), n_ao, n_ao), float)
        if a.quadrupole:
            Q_mat = np.zeros((6, len(rs), n_ao, n_ao), float)
    else:
        n_blocks = len(keys)
        atom_pairs = np.empty((n_blocks, 5), dtype=np.int64)
        chunk_shapes = np.empty((n_blocks, 2), dtype=np.int64)
        chunk_boundaries = np.zeros(n_blocks + 1, dtype=np.int64)
        block_index = {}
        for m_idx, k in enumerate(keys):
            i, j = k[3] - 1, k[4] - 1
            ni, nj = counts[i], counts[j]
            atom_pairs[m_idx] = (k[0], k[1], k[2], i, j)
            chunk_shapes[m_idx] = (ni, nj)
            chunk_boundaries[m_idx + 1] = chunk_boundaries[m_idx] + ni * nj
            block_index[k] = m_idx
        nnz = int(chunk_boundaries[-1])
        h5_csr = h5py.File(tmp_h5, "w")
        h5_csr.create_dataset("b", data=bs_ang, dtype=np.float64)
        h5_csr.create_dataset("atom_pairs", data=atom_pairs, dtype=np.int64)
        h5_csr.create_dataset("chunk_boundaries", data=chunk_boundaries, dtype=np.int64)
        h5_csr.create_dataset("chunk_shapes", data=chunk_shapes, dtype=np.int64)
        ds_ire = h5_csr.create_dataset("I_entries_re", shape=(nb, nnz), dtype=np.float64)
        ds_iim = h5_csr.create_dataset("I_entries_im", shape=(nb, nnz), dtype=np.float64)
        ds_x = h5_csr.create_dataset("X_entries", shape=(3, nnz), dtype=np.float64)
        if a.quadrupole:
            ds_q = h5_csr.create_dataset("Q_entries", shape=(6, nnz), dtype=np.float64)

    worst = 0.0
    worst_info = None
    try:
        if a.workers <= 1 or len(keys) <= 1:
            init_worker(state)
            iterator = (block(k) for k in keys)
            pool_ctx = None
        else:
            pool_ctx = Pool(a.workers, initializer=init_worker, initargs=(state,))
            iterator = pool_ctx.imap_unordered(block, keys, chunksize=max(1, len(keys) // (4 * a.workers)))

        try:
            for k, blk_res in iterator:
                if perms is not None:
                    blk_res = blk_res[:, perms[k[3] - 1], :][:, :, perms[k[4] - 1]]
                if k in refs:
                    s = refs[k]
                    diff = blk_res[0].real - s
                    ratio = np.abs(diff) / (a.atol + 1e-3 * np.abs(s))
                    rmax = float(ratio.max())
                    if rmax > worst:
                        worst = rmax
                        ij = np.unravel_index(int(ratio.argmax()), ratio.shape)
                        worst_info = dict(
                            key=list(k), elem=[int(ij[0]), int(ij[1])],
                            ref=float(s[ij]), got=float(blk_res[0].real[ij]),
                            max_abs_block=float(np.abs(diff).max()),
                        )
                if a.format == "dense":
                    i, j = k[3] - 1, k[4] - 1
                    ir = rmap[k[:3]]
                    if nb > 0:
                        data[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = blk_res[1:nb + 1]
                    X[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = blk_res[nb + 1 : nb + 4].real
                    if a.quadrupole:
                        Q_mat[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = blk_res[nb + 4 : nb + 10].real
                else:
                    m_idx = block_index[k]
                    r0, r1 = int(chunk_boundaries[m_idx]), int(chunk_boundaries[m_idx + 1])
                    if r1 > r0:
                        if nb > 0:
                            ds_ire[:, r0:r1] = blk_res[1:nb + 1].real.reshape(nb, r1 - r0)
                            ds_iim[:, r0:r1] = blk_res[1:nb + 1].imag.reshape(nb, r1 - r0)
                        ds_x[:, r0:r1] = blk_res[nb + 1 : nb + 4].real.reshape(3, r1 - r0)
                        if a.quadrupole:
                            ds_q[:, r0:r1] = blk_res[nb + 4 : nb + 10].real.reshape(6, r1 - r0)
        finally:
            if pool_ctx is not None:
                pool_ctx.close()
                pool_ctx.join()

        report = dict(
            blocks=len(keys), b_vectors=nb, quality=a.quality, seconds=round(time.time() - t0, 1),
            b0_mixed_tolerance_ratio=worst, b0_passed=worst < 1.0, b0_worst=worst_info,
            elements=elements, counts=counts, format=a.format, orbital_order=orbital_order_label,
            cutoff_mode="sum_of_rc_lens", approximation_level="exact_pao_quadrature",
            pao_files={el: str(paos[el]) for el in set(elements)},
            quadrupole=bool(a.quadrupole),
            pure_geometry=bool(a.pure_geometry or not refs),
        )
        if a.format == "csr":
            report["nnz"] = int(chunk_boundaries[-1])
        out_path.with_suffix(".json").write_text(json.dumps(report, indent=2))
        report["b0_atol"] = a.atol
        print(json.dumps(report), flush=True)

        if worst >= 1.0:
            if h5_csr is not None:
                h5_csr.close()
                h5_csr = None
            if tmp_h5.exists():
                tmp_h5.unlink()
            sys.exit("b=0 PAO audit failed: integrals do not reproduce overlaps.h5 (check PAO files / quadrature)")

        if a.format == "dense":
            with h5py.File(tmp_h5, "w") as f:
                f["R"] = np.array(rs, dtype=np.int64).reshape(-1, 3)
                f["b"] = bs_ang
                f["I_re"] = data.real
                f["I_im"] = data.imag
                f["X"] = X
                if a.quadrupole:
                    f["Q"] = Q_mat
                f["report_json"] = json.dumps(report)
                _set_hdf5_metadata(
                    f, fmt="dense", n_ao=n_ao, quality=a.quality,
                    orbital_order=orbital_order_label, order_mapping=order_mapping, b0_passed=True,
                )
        else:
            h5_csr["report_json"] = json.dumps(report)
            _set_hdf5_metadata(
                h5_csr, fmt="csr", n_ao=n_ao, quality=a.quality,
                orbital_order=orbital_order_label, order_mapping=order_mapping, b0_passed=True,
            )
            h5_csr.close()
            h5_csr = None

        os.replace(tmp_h5, out_path)
        if cache_h5 is not None:
            cache_h5.parent.mkdir(parents=True, exist_ok=True)
            cache_tmp = cache_h5.with_name(f"{cache_h5.name}.tmp.{os.getpid()}.h5")
            shutil.copy2(out_path, cache_tmp)
            os.replace(cache_tmp, cache_h5)
    except BaseException:
        if h5_csr is not None:
            h5_csr.close()
        if tmp_h5.exists():
            tmp_h5.unlink()
        raise


if __name__ == "__main__":
    main()
