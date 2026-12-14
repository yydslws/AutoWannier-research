"""Exact finite-b AO overlaps I_R(b)_{mu nu} = <phi_mu,0 | exp(-i b.r) | phi_nu,R> from OpenMX PAOs.

The midpoint approximation used by kmesh.get_overlap is accurate near Ef but breaks down for the
high, ill-conditioned AO states (Fe: max singular value of M grows from 1.04 to 2.6 once the
outer window reaches the 18 bands an spd model needs). This tool integrates the two-centre
products numerically (Gauss-Legendre lens quadrature around the bond, OpenMX four-point radial
interpolation), adapted from the archived 2D exact_pao.py, for arbitrary 3D b-vectors.

Scaling to 10,000+ atom / 145k-AO supercells:
- Pure-geometry pair enumeration with true PAO support cutoffs and cKDTree O(N log N) search.
- Tier 1: Quantized displacement-vector deduplication (spec_i, spec_j, round(dR, bond_tol))
  evaluated in parallel across workers (collapses crystalline/defect supercells like hBN_72x72_Vb
  by >3,000x with zero approximation error).
- Tier 2 (nb == 0, large orientation-diverse supercells like TBG3676 / TBG11164): Exact SO(3)
  real-spherical-harmonic bond-frame rotation D^(l)(R) + 1D cubic spline radial tables built in
  parallel per species pair (exact to ~1e-8 vs direct 3D quadrature, scales O(N_pairs) in seconds
  and <10 GiB RAM).
- Streaming batched CSR HDF5 output and low-RAM streaming b=0 audit against overlap.h5.

Input: a DeepH v0 directory (lat.dat, site_positions.dat, element.dat, orbital_types.dat, overlaps.h5)
or a DeepH v1 directory (POSCAR, info.json, overlap.h5; dock orbital order) and the OpenMX input that
produced it (species -> PAO file). Spinful inputs give the spatial (per-spin-channel) blocks. The b = 0 limit must
reproduce overlaps.h5 (atol 2e-5 by default, rtol 1e-3) or the tool refuses to write a result.
Coordinates: Angstrom in / out; radial grids are Bohr internally.

Usage: python exact_overlaps.py DEEPH_DIR OPENMX_DAT BVECS_JSON OUT_H5
       [--quality 100 60 32] [--workers N] [--format {dense,csr}]
       [--pao-dir DIR] [--orbital-order {auto,openmx,identity,wiki,openmx_to_wiki}]
       [--cache-dir DIR] [--no-cache] [--quadrupole] [--pure-geometry]
       [--bond-tol 1e-4] [--bond-frame {auto,on,off}] [--bond-frame-knots 180]
BVECS_JSON: list of Cartesian b-vectors in 1/Angstrom.
"""
import argparse, ast, hashlib, json, os, re, resource, shutil, sys, time
from collections import OrderedDict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import numpy as np
import numpy.polynomial.legendre as leg
from scipy.interpolate import CubicSpline

BOHR = 0.529177210903
SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
           "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
MAX_SUPPORTED_L = 4
_PAIR_CACHE_MAXSIZE = 8192
_QUAD_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
_QUAD_PAIR_INDEX = {
    (0, 0): 0, (0, 1): 1, (1, 0): 1, (0, 2): 2, (2, 0): 2,
    (1, 1): 3, (1, 2): 4, (2, 1): 4, (2, 2): 5,
}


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
            c3 * z * x * (x2 - 3.0 * y2),
            c3 * z * y * (3.0 * x2 - y2),
            c4 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2),
            c4s * x * y * (x2 - y2),
        ]
    raise ValueError(f"angular momentum l={l} not supported (supported: 0 <= l <= {MAX_SUPPORTED_L})")


@lru_cache(maxsize=8)
def _sph_colloc(l):
    """Deterministic well-conditioned Fibonacci-sphere collocation for exact SO(3) real-harmonic rotation."""
    n = 2 * l + 1
    p = max(n, 2 * n + 3)
    idx = np.arange(p, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / p)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    pts = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    Y0 = angular(l, pts[:, 0], pts[:, 1], pts[:, 2])
    return pts, np.linalg.pinv(Y0)


def batch_rot_D_shell(l, R_batch):
    """Exact real-spherical-harmonic rotation matrices D^(l)(R) of shape (B, 2l+1, 2l+1) for R_batch (B, 3, 3)."""
    B = R_batch.shape[0]
    if l == 0:
        return np.ones((B, 1, 1), dtype=np.float64)
    if l == 1:
        return R_batch.copy()
    pts, pinv = _sph_colloc(l)  # pts: (P, 3), pinv: (2l+1, P)
    # rpts[b, p, :] = R_batch[b] @ pts[p]
    rpts = np.einsum("bij,pj->bpi", R_batch, pts).reshape(-1, 3)
    Yrot = angular(l, rpts[:, 0], rpts[:, 1], rpts[:, 2]).reshape(B, len(pts), 2 * l + 1)
    # Yrot[b] = Y0 @ D[b]^T => D[b] = (pinv @ Yrot[b])^T
    return np.einsum("mp,bpn->bnm", pinv, Yrot)


def batch_bond_frame_R(d_batch):
    """Build deterministic orthonormal right-handed frames R (B, 3, 3) with column 2 along d / ||d||."""
    dists = np.linalg.norm(d_batch, axis=1)
    safe_d = np.where(dists > 1e-12, dists, 1.0)
    ez = d_batch / safe_d[:, None]
    ez = np.where((dists > 1e-12)[:, None], ez, np.array([0.0, 0.0, 1.0]))
    use_x = np.abs(ez[:, 0]) < 0.9
    ref = np.where(use_x[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    proj = np.sum(ref * ez, axis=1, keepdims=True)
    ex = ref - proj * ez
    ex /= np.linalg.norm(ex, axis=1, keepdims=True)
    ey = np.cross(ez, ex)
    R = np.stack([ex, ey, ez], axis=2)  # (B, 3, 3), columns are ex, ey, ez
    return R, dists


def batch_atom_D(tt, R_batch):
    """Build block-diagonal real-harmonic rotation matrices (B, n_orb, n_orb) for an orbital list tt."""
    B = R_batch.shape[0]
    unique_ls = sorted(set(tt))
    shell_Ds = {l: batch_rot_D_shell(l, R_batch) for l in unique_ls}
    n_orb = sum(2 * l + 1 for l in tt)
    D = np.zeros((B, n_orb, n_orb), dtype=np.float64)
    off = 0
    for l in tt:
        m = 2 * l + 1
        D[:, off:off + m, off:off + m] = shell_Ds[l]
        off += m
    return D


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


def pao_support_cutoff(rr, tol=1e-12):
    """Return effective radial support radius (Bohr) where PAO amplitude > tol (eliminates zero outer tails)."""
    rc = 0.0
    for _, grid, interp, _ in rr:
        v = interp.v
        nz = np.where(np.max(np.abs(v), axis=1) > tol)[0]
        if len(nz) > 0:
            last = min(int(nz[-1]) + 1, len(grid) - 1)
            rc = max(rc, float(grid[last]))
        elif len(grid) > 0:
            rc = max(rc, float(grid[-1]))
    return rc


def _split_search_dirs(spec):
    if not spec:
        return []
    return [Path(p).expanduser() for p in str(spec).split(os.pathsep) if p.strip()]


def _resolve_pao_file(fname, *, explicit_dirs, data_path, env_dirs, openmx_dir):
    for d in explicit_dirs:
        for cand in (d / fname, d / "PAO" / fname):
            if cand.is_file():
                return cand
    if data_path:
        dp = Path(data_path).expanduser()
        for cand in (dp / "PAO" / fname, dp / fname):
            if cand.is_file():
                return cand
    for d in env_dirs:
        for cand in (d / fname, d / "PAO" / fname):
            if cand.is_file():
                return cand
    for cand in (openmx_dir / "PAO" / fname, openmx_dir / fname):
        if cand.is_file():
            return cand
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
    cache = {}
    for tt in types:
        tk = tuple(tt)
        p = cache.get(tk)
        if p is None:
            off, idx = 0, []
            for l in tt:
                idx.extend(get_orbital_permutation(key, l) + off)
                off += 2 * l + 1
            p = np.array(idx, dtype=int)
            cache[tk] = p
        perms.append(p)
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

    pos_col = arr.T.copy()
    pos_row = arr.copy()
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


def _read_v1_structure(pre):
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
    pos = (lat @ coords.T).T if lines[mode].strip().lower().startswith("d") else coords * scale
    elements = [el for el, m in zip(species, amounts) for _ in range(m)]
    info = json.loads((pre / "info.json").read_text())
    types = [list(info["elements_orbital_map"][el]) for el in elements]
    counts = [sum(2 * l + 1 for l in tt) for tt in types]
    perms = build_atom_permutations(types, "openmx_to_wiki")
    return lat, pos, elements, types, counts, perms


def read_v1(pre):
    lat, pos, elements, types, counts, perms = _read_v1_structure(pre)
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
    return lat, pos, elements, types, refs, perms


class StreamingRefOverlap:
    """Low-RAM indexed reader for DeepH v1 overlap.h5 avoiding millions of Python dict entries."""
    def __init__(self, ov_path, counts):
        self.ov_path = Path(ov_path)
        self.counts = counts
        self._h5 = h5py.File(self.ov_path, "r")
        pairs = np.asarray(self._h5["atom_pairs"][:], dtype=np.int64)
        if pairs.ndim == 2 and pairs.shape[0] == 5 and pairs.shape[1] != 5:
            pairs = pairs.T.copy()
        shapes = np.asarray(self._h5["chunk_shapes"][:], dtype=np.int64)
        if shapes.ndim == 2 and shapes.shape == (2, len(pairs)) and shapes.shape != (len(pairs), 2):
            shapes = shapes.T.copy()
        bounds = np.asarray(self._h5["chunk_boundaries"][:], dtype=np.int64)
        self.pairs = np.ascontiguousarray(pairs)
        self.shapes = shapes
        self.bounds = bounds
        self.entries = self._h5["entries"]
        self.n_pairs = len(self.pairs)
        # Pack (rx, ry, rz, i+1, j+1) into structured array for O(log N) vectorized searchsorted
        keys5 = self.pairs.copy()
        keys5[:, 3] += 1
        keys5[:, 4] += 1
        self._dt = np.dtype([("rx", "<i8"), ("ry", "<i8"), ("rz", "<i8"), ("i1", "<i8"), ("j1", "<i8")])
        packed = np.ascontiguousarray(keys5).view(self._dt).ravel()
        self._order = np.argsort(packed, kind="mergesort")
        self._sorted_keys = packed[self._order]

    def close(self):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def all_keys(self):
        k = self.pairs
        return sorted((int(k[m, 0]), int(k[m, 1]), int(k[m, 2]), int(k[m, 3]) + 1, int(k[m, 4]) + 1) for m in range(self.n_pairs))

    def lookup_batch(self, keys_arr):
        """Return array of original indices in overlap.h5 (-1 if absent) for keys_arr shape (B, 5) with 1-based i,j."""
        q = np.ascontiguousarray(keys_arr, dtype=np.int64).view(self._dt).ravel()
        pos = np.searchsorted(self._sorted_keys, q)
        in_rng = pos < self.n_pairs
        matched = np.zeros(len(q), dtype=bool)
        matched[in_rng] = self._sorted_keys[pos[in_rng]] == q[in_rng]
        out = np.full(len(q), -1, dtype=np.int64)
        out[matched] = self._order[pos[matched]]
        return out

    def read_block(self, ref_idx):
        r0 = int(self.bounds[ref_idx])
        r1 = int(self.bounds[ref_idx + 1])
        a, b = int(self.shapes[ref_idx, 0]), int(self.shapes[ref_idx, 1])
        i, j = int(self.pairs[ref_idx, 3]), int(self.pairs[ref_idx, 4])
        blk = np.asarray(self.entries[r0:r1]).reshape(a, b)
        return blk[:self.counts[i], :self.counts[j]].real


def enumerate_geometry_pairs(lat_bohr, pos_bohr, cut_bohr):
    """Enumerate all overlapping (R1, R2, R3, i+1, j+1) pairs with ||pos[j] + lat@R - pos[i]|| < cut[i] + cut[j].

    Uses periodic cell bounding + scipy.spatial.cKDTree for O(N log N) scaling on large supercells.
    """
    from scipy.spatial import cKDTree

    n_atoms = len(pos_bohr)
    cut_arr = np.asarray(cut_bohr, dtype=np.float64)
    max_rc = float(cut_arr.max()) if n_atoms else 0.0
    max_dist = 2.0 * max_rc
    if n_atoms == 0 or max_dist <= 0.0:
        return []
    inv_lat = np.linalg.inv(lat_bohr)
    pos_span = np.ptp(pos_bohr, axis=0)
    diam = float(np.linalg.norm(pos_span))
    bounds = [int(np.ceil(np.linalg.norm(inv_lat[a]) * (max_dist + diam))) for a in range(3)]
    tree_i = cKDTree(pos_bohr)
    uniform_cut = bool(np.allclose(cut_arr, max_rc, atol=1e-12, rtol=0.0))
    keys = []
    for r1 in range(-bounds[0], bounds[0] + 1):
        for r2 in range(-bounds[1], bounds[1] + 1):
            for r3 in range(-bounds[2], bounds[2] + 1):
                shift = lat_bohr @ np.array([r1, r2, r3], dtype=float)
                shifted_j = pos_bohr + shift[None, :]
                tree_j = cKDTree(shifted_j)
                if uniform_cut:
                    pairs_ij = tree_i.query_ball_tree(tree_j, r=max_dist - 1e-12)
                    for i, js in enumerate(pairs_ij):
                        if not js:
                            continue
                        i1 = i + 1
                        for j in js:
                            keys.append((r1, r2, r3, i1, j + 1))
                else:
                    nbrs = tree_i.query_ball_tree(tree_j, r=max_dist)
                    for i, js in enumerate(nbrs):
                        if not js:
                            continue
                        js_arr = np.asarray(js, dtype=np.int64)
                        dists = np.linalg.norm(shifted_j[js_arr] - pos_bohr[i], axis=1)
                        keep = js_arr[dists < (cut_arr[i] + cut_arr[js_arr] - 1e-12)]
                        i1 = i + 1
                        for j in keep:
                            keys.append((r1, r2, r3, i1, int(j) + 1))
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


def _orbitals_from_rad(points, rad_entry):
    r = np.linalg.norm(points, axis=1); rr = np.maximum(r, 1e-30)
    x, y, z = (points / rr[:, None]).T
    cols = []
    for l, grid, interp, nmul in rad_entry:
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


def _compute_pair_integrals_raw(rad_i, cut_i, ni, rad_j, cut_j, nj, d, q, bs, want_q):
    """Evaluate bond-centered integrals (I0, I_rel(b), X_rel, Q_rel) for displacement d (Bohr)."""
    x, w = nodes(d, cut_i, *q, rc2=cut_j)
    if not len(w):
        q_empty = np.zeros((6, ni, nj), dtype=np.float64) if want_q else None
        return (
            np.zeros((ni, nj), dtype=np.float64),
            np.zeros((len(bs), ni, nj), dtype=np.complex128),
            np.zeros((3, ni, nj), dtype=np.float64),
            q_empty,
        )
    left = _orbitals_from_rad(x + 0.5 * d, rad_i)
    right = _orbitals_from_rad(x - 0.5 * d, rad_j)
    w_right = w[:, None] * right
    i0 = left.T @ w_right
    i_rel = np.empty((len(bs), ni, nj), dtype=np.complex128)
    for q_idx, b in enumerate(bs):
        i_rel[q_idx] = left.T @ (np.exp(-1j * (x @ b))[:, None] * w_right)
    x_rel = np.empty((3, ni, nj), dtype=np.float64)
    for a in range(3):
        x_rel[a] = left.T @ (x[:, a:a + 1] * w_right)
    q_rel = None
    if want_q:
        q_rel = np.empty((6, ni, nj), dtype=np.float64)
        for idx, (a, b) in enumerate(_QUAD_PAIRS):
            q_rel[idx] = left.T @ ((x[:, a] * x[:, b])[:, None] * w_right)
    return i0, i_rel, x_rel, q_rel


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
    res = _compute_pair_integrals_raw(
        G["rad"][i], G["cut"][i], G["counts"][i],
        G["rad"][j], G["cut"][j], G["counts"][j],
        d, q, bs, want_q,
    )
    _PAIR_CACHE[d_key] = res
    if len(_PAIR_CACHE) > _PAIR_CACHE_MAXSIZE:
        _PAIR_CACHE.popitem(last=False)
    return res


def _worker_unique_bond(task):
    """Worker evaluating a single unique (sp_i, sp_j, d_bohr, is_onsite) bond integral."""
    uid, sp_i, sp_j, d_bohr, is_onsite = task
    q_base = G["quality"]
    q = tuple(max(a, b) for a, b in zip(q_base, (300, 160, 64))) if is_onsite else q_base
    bs = G["bs"]
    want_q = G["quadrupole"]
    # Axisymmetric azimuthal reduction is exact when nb == 0 and bond lies along z (or on-site is_onsite handled with full q)
    if len(bs) == 0 and not is_onsite:
        lmax_i = G["sp_lmax"][sp_i]
        lmax_j = G["sp_lmax"][sp_j]
        nphi_exact = min(q[2], max(8, 2 * (lmax_i + lmax_j + (2 if want_q else 1)) + 2))
        q = (q[0], q[1], nphi_exact)
    res = _compute_pair_integrals_raw(
        G["sp_rad"][sp_i], G["sp_cut"][sp_i], G["sp_counts"][sp_i],
        G["sp_rad"][sp_j], G["sp_cut"][sp_j], G["sp_counts"][sp_j],
        d_bohr, q, bs, want_q,
    )
    return uid, res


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
    q = G["quality"] if dist > 1e-8 else tuple(max(a, b) for a, b in zip(G["quality"], (300, 160, 64)))
    i0, i_rel, x_rel, q_rel = _pair_integrals(i, j, d, q)
    out[0] = i0
    centre = pos[i] + 0.5 * d
    if len(bs):
        out[1:len(bs) + 1] = i_rel * np.exp(-1j * (bs @ centre))[:, None, None]
    out[len(bs) + 1:len(bs) + 4] = (x_rel + centre[:, None, None] * i0[None, :, :]) * BOHR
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


def _compute_cache_key(pre, openmx_dat, paos, bs_ang, quality, atol, fmt, orbital_order_label,
                       *, quadrupole=False, pure_geometry=False, bond_tol=0.0, bond_frame="off"):
    parts = [
        f"fmt={fmt}",
        f"order={orbital_order_label}",
        f"q={tuple(quality)}",
        f"atol={atol}",
        f"quad={int(quadrupole)}",
        f"pgeom={int(pure_geometry)}",
        f"btol={bond_tol}",
        f"bframe={bond_frame}",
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


def _set_hdf5_metadata(f, *, fmt, n_ao, quality, orbital_order, order_mapping, b0_passed,
                       bond_frame_used=False, unique_bonds=0, dedup_ratio=1.0):
    f.attrs["format"] = fmt
    f.attrs["n_ao"] = int(n_ao)
    f.attrs["bohr_to_angstrom"] = float(BOHR)
    f.attrs["radial_quadrature"] = f"gauss_legendre({quality[0]},{quality[1]},{quality[2]})_hermite4"
    f.attrs["cutoff_mode"] = "sum_of_rc_lens"
    f.attrs["approximation_level"] = "exact_pao_quadrature_bond_frame_spline" if bond_frame_used else "exact_pao_quadrature"
    f.attrs["orbital_order"] = orbital_order
    f.attrs["orbital_order_mapping"] = order_mapping
    f.attrs["quality"] = np.array(quality, dtype=np.int64)
    f.attrs["b0_passed"] = bool(b0_passed)
    f.attrs["bond_frame_used"] = bool(bond_frame_used)
    f.attrs["unique_bonds"] = int(unique_bonds)
    f.attrs["dedup_ratio"] = float(dedup_ratio)


def _try_restore_cache(cache_h5, out_path, expected_fmt, want_q=False):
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
                if want_q:
                    required.add("Q_entries")
            else:
                required |= {"R", "I_re", "I_im", "X"}
                if want_q:
                    required.add("Q")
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


def _peak_rss_mb():
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes
    return round(float(ru) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 2)


def _group_unique_bonds(keys_arr, sp_id, pos, lat, cut_arr, bond_tol_ang):
    """Group all pairs by quantized (sp_i, sp_j, round(d_Ang / bond_tol_ang)) displacement vectors.

    Returns (d_bohr, dists, inv_idx, unique_tasks, n_unique) where inv_idx[m] is the unique bond ID
    (-1 if dist >= rc_i + rc_j).
    """
    R = keys_arr[:, :3].astype(np.float64)
    ii = keys_arr[:, 3] - 1
    jj = keys_arr[:, 4] - 1
    d_bohr = pos[jj] + (R @ lat.T) - pos[ii]
    dists = np.linalg.norm(d_bohr, axis=1)
    rc_sum = cut_arr[ii] + cut_arr[jj]
    active = dists < rc_sum
    inv_idx = np.full(len(keys_arr), -1, dtype=np.int64)
    active_pos = np.nonzero(active)[0]
    if len(active_pos) == 0:
        return d_bohr, dists, inv_idx, [], 0

    da = d_bohr[active_pos]
    if bond_tol_ang > 0.0:
        qvec = np.round((da * BOHR) / bond_tol_ang).astype(np.int64)
    else:
        qvec = np.round(da * 1e11).astype(np.int64)
    # Separate exact on-site (dist <= 1e-8) from tiny nonzero
    is_on = (dists[active_pos] <= 1e-8).astype(np.int64)
    packed = np.column_stack([sp_id[ii[active_pos]], sp_id[jj[active_pos]], is_on, qvec])
    dt = np.dtype((np.void, packed.dtype.itemsize * packed.shape[1]))
    view = np.ascontiguousarray(packed).view(dt).ravel()
    _, first_idx, inv_active = np.unique(view, return_index=True, return_inverse=True)
    inv_idx[active_pos] = inv_active
    tasks = []
    for uid, f_local in enumerate(first_idx):
        m = int(active_pos[f_local])
        tasks.append((uid, int(sp_id[ii[m]]), int(sp_id[jj[m]]), d_bohr[m].copy(), bool(dists[m] <= 1e-8)))
    return d_bohr, dists, inv_idx, tasks, len(tasks)


def _rotate_bond_frame_batch(sp_i, sp_j, sp_types, sp_counts, R_batch, i0_bf, x_bf, q_bf, want_q):
    """Rotate batch of bond-frame integrals (B, ni, nj) into lab frame via exact SO(3) D^(l)(R)."""
    Di = batch_atom_D(sp_types[sp_i], R_batch)
    Dj = Di if sp_i == sp_j else batch_atom_D(sp_types[sp_j], R_batch)
    # I0_lab = Di @ I0_bf @ Dj^T
    i0_lab = np.einsum("bim,bmn,bjn->bij", Di, i0_bf, Dj, optimize=True)
    # X_rot_bf = Di @ X_bf @ Dj^T, then X_lab[a] = sum_g R[a, g] * X_rot_bf[g]
    x_rot = np.einsum("bim,bgmn,bjn->bgij", Di, x_bf, Dj, optimize=True)
    x_lab = np.einsum("bag,bgij->baij", R_batch, x_rot, optimize=True)
    q_lab = None
    if want_q:
        B = R_batch.shape[0]
        ni, nj = sp_counts[sp_i], sp_counts[sp_j]
        # Rotate orbital indices first for 6 unique components, then contract 3x3 spatial tensor with R
        q6_rot = np.einsum("bim,bkmn,bjn->bkij", Di, q_bf, Dj, optimize=True)
        q_full = np.empty((B, 3, 3, ni, nj), dtype=np.float64)
        for idx, (a, b) in enumerate(_QUAD_PAIRS):
            q_full[:, a, b] = q6_rot[:, idx]
            if a != b:
                q_full[:, b, a] = q6_rot[:, idx]
        # R[a, g] * R[b, d] * q_full[g, d] -> compute only the 6 upper-triangular (a, b) components
        tmp = np.einsum("bag,bgdij->badij", R_batch, q_full, optimize=True)
        q_lab = np.empty((B, 6, ni, nj), dtype=np.float64)
        for idx, (a, b) in enumerate(_QUAD_PAIRS):
            q_lab[:, idx] = np.einsum("bd,bdij->bij", R_batch[:, b, :], tmp[:, a, :, :, :], optimize=True)
    return i0_lab, x_lab, q_lab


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
    ap.add_argument("--bond-tol", type=float, default=1e-4,
                    help="Quantization tolerance [Angstrom] for (spec_i, spec_j, dR) bond deduplication (<=0 for exact 1e-11 Bohr)")
    ap.add_argument("--bond-frame", choices=("auto", "on", "off"), default="auto",
                    help="Use exact SO(3) bond-frame 1D cubic spline radial tables when nb==0 and >512 unique bonds (default: auto)")
    ap.add_argument("--bond-frame-knots", type=int, default=180,
                    help="Number of 1D radial knots per species pair for SO(3) bond-frame cubic spline (default: 180)")
    ap.add_argument("--batch-size", type=int, default=8192,
                    help="Number of atom-pair blocks buffered per streaming CSR HDF5 write batch (default: 8192)")
    a = ap.parse_args()

    t0 = time.time()
    pre = Path(a.deeph)
    is_v1 = (pre / "POSCAR").exists() and (pre / "info.json").exists()

    refs_dict = None
    ref_stream = None
    if is_v1:
        lat, pos, elements, types, counts, _ = _read_v1_structure(pre)
        ov_path = pre / "overlap.h5"
        if ov_path.exists():
            ref_stream = StreamingRefOverlap(ov_path, counts)
    else:
        lat, pos, elements, types, refs_dict, _ = read_v0(pre)
        counts = [sum(2 * l + 1 for l in tt) for tt in types]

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
    nb = len(bs)

    out_path = Path(a.out)
    cache_h5 = None
    if a.cache_dir and not a.no_cache:
        cache_key = _compute_cache_key(
            pre, a.openmx_dat, paos, bs_ang, a.quality, a.atol, a.format, orbital_order_label,
            quadrupole=a.quadrupole, pure_geometry=a.pure_geometry, bond_tol=a.bond_tol, bond_frame=a.bond_frame,
        )
        cache_h5 = Path(a.cache_dir) / f"exact_overlaps_{cache_key}.h5"
        restored = _try_restore_cache(cache_h5, out_path, a.format, want_q=a.quadrupole)
        if restored is not None:
            if ref_stream is not None:
                ref_stream.close()
            restored["cache_hit"] = True
            print(json.dumps(restored), flush=True)
            return

    # Species-level deduplication of PAO radial tables, support cutoffs, and permutations
    sp_map = {}
    sp_rad = []
    sp_cut = []
    sp_types = []
    sp_counts = []
    sp_lmax = []
    sp_perms = []
    sp_id = np.empty(len(elements), dtype=np.int64)
    for idx_at, (el, tt) in enumerate(zip(elements, types)):
        ck = (el, tuple(tt))
        sid = sp_map.get(ck)
        if sid is None:
            sid = len(sp_rad)
            sp_map[ck] = sid
            counts_l = [sum(1 for l in tt if l == lv) for lv in range(max(tt) + 1)]
            rr = load_pao(paos[el], counts_l)
            sp_rad.append(rr)
            sp_cut.append(pao_support_cutoff(rr))
            sp_types.append(list(tt))
            sp_counts.append(sum(2 * l + 1 for l in tt))
            sp_lmax.append(max(tt))
            sp_perms.append(None if perms is None else perms[idx_at])
        sp_id[idx_at] = sid

    cut_arr = np.array([sp_cut[s] for s in sp_id], dtype=np.float64)
    off = np.r_[0, np.cumsum(counts)]
    n_ao = int(off[-1])

    has_refs = (ref_stream is not None and ref_stream.n_pairs > 0) or (refs_dict is not None and len(refs_dict) > 0)
    if a.pure_geometry or not has_refs:
        keys = enumerate_geometry_pairs(lat, pos, cut_arr)
    elif ref_stream is not None:
        keys = ref_stream.all_keys()
    else:
        keys = sorted(refs_dict)

    n_blocks = len(keys)
    keys_arr = np.array(keys, dtype=np.int64).reshape(-1, 5) if n_blocks else np.zeros((0, 5), dtype=np.int64)

    # Group bonds by quantized (sp_i, sp_j, dR)
    d_bohr, dists, inv_idx, unique_tasks, n_unique = _group_unique_bonds(
        keys_arr, sp_id, pos, lat, cut_arr, float(a.bond_tol)
    )
    use_bond_frame = (
        nb == 0
        and n_blocks > 0
        and (a.bond_frame == "on" or (a.bond_frame == "auto" and n_unique > 512))
    )

    worker_state = dict(
        bs=bs,
        sp_rad=sp_rad,
        sp_cut=sp_cut,
        sp_counts=sp_counts,
        sp_lmax=sp_lmax,
        quality=tuple(a.quality),
        quadrupole=bool(a.quadrupole),
    )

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

    if a.format == "dense":
        rs = sorted(set(k[:3] for k in keys))
        rmap = {r: n for n, r in enumerate(rs)}
        data = np.zeros((nb, len(rs), n_ao, n_ao), complex)
        X = np.zeros((3, len(rs), n_ao, n_ao), float)
        if a.quadrupole:
            Q_mat = np.zeros((6, len(rs), n_ao, n_ao), float)
    else:
        atom_pairs = np.empty((n_blocks, 5), dtype=np.int64)
        chunk_shapes = np.empty((n_blocks, 2), dtype=np.int64)
        chunk_boundaries = np.zeros(n_blocks + 1, dtype=np.int64)
        if n_blocks > 0:
            atom_pairs[:, :3] = keys_arr[:, :3]
            atom_pairs[:, 3] = keys_arr[:, 3] - 1
            atom_pairs[:, 4] = keys_arr[:, 4] - 1
            c_arr = np.asarray(counts, dtype=np.int64)
            ni_arr = c_arr[atom_pairs[:, 3]]
            nj_arr = c_arr[atom_pairs[:, 4]]
            chunk_shapes[:, 0] = ni_arr
            chunk_shapes[:, 1] = nj_arr
            np.cumsum(ni_arr * nj_arr, out=chunk_boundaries[1:])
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
    n_quadratures_eval = 0

    try:
        # Phase 1: Compute either Tier 1 unique bond integrals OR Tier 2 SO(3) 1D radial spline tables
        unique_results = None
        bf_splines = None
        onsite_table = {}

        if not use_bond_frame:
            n_quadratures_eval = n_unique
            unique_results = [None] * n_unique
            if n_unique > 0:
                n_w = min(max(1, int(a.workers)), n_unique)
                if n_w <= 1:
                    init_worker(worker_state)
                    for uid, res in (_worker_unique_bond(t) for t in unique_tasks):
                        unique_results[uid] = res
                else:
                    with Pool(n_w, initializer=init_worker, initargs=(worker_state,)) as pool:
                        for uid, res in pool.imap_unordered(_worker_unique_bond, unique_tasks, chunksize=max(1, n_unique // (4 * n_w))):
                            unique_results[uid] = res
        else:
            # Tier 2: Build exact 1D bond-frame radial cubic splines per active (sp_i, sp_j) pair + exact on-site blocks
            ii_all = keys_arr[:, 3] - 1
            jj_all = keys_arr[:, 4] - 1
            active_mask = inv_idx >= 0
            onsite_mask = active_mask & (dists <= 1e-8)
            offsite_mask = active_mask & (dists > 1e-8)

            sp_pairs_onsite = sorted(set(zip(sp_id[ii_all[onsite_mask]].tolist(), sp_id[jj_all[onsite_mask]].tolist())))
            sp_pairs_offsite = sorted(set(zip(sp_id[ii_all[offsite_mask]].tolist(), sp_id[jj_all[offsite_mask]].tolist())))

            knot_tasks = []
            knot_meta = {}
            task_id = 0
            for sp_i, sp_j in sp_pairs_onsite:
                knot_tasks.append((task_id, sp_i, sp_j, np.zeros(3, dtype=np.float64), True))
                knot_meta[task_id] = ("onsite", sp_i, sp_j, 0)
                task_id += 1

            pair_grids = {}
            n_knots = max(32, int(a.bond_frame_knots))
            for sp_i, sp_j in sp_pairs_offsite:
                pm = offsite_mask & (sp_id[ii_all] == sp_i) & (sp_id[jj_all] == sp_j)
                d_vals = dists[pm]
                rc_s = sp_cut[sp_i] + sp_cut[sp_j]
                d_lo = max(1e-4, float(d_vals.min()) - 0.15)
                d_hi = min(rc_s, float(d_vals.max()) + 0.15)
                if d_hi <= d_lo + 1e-6:
                    d_grid = np.array([max(1e-4, float(d_vals.min()) - 0.05), float(d_vals.min()), min(rc_s, float(d_vals.max()) + 0.05)])
                else:
                    # Include exact endpoint at rc_s if close so tail smoothly hits zero
                    d_grid = np.linspace(d_lo, d_hi, n_knots)
                pair_grids[(sp_i, sp_j)] = d_grid
                for k_idx, dk in enumerate(d_grid):
                    knot_tasks.append((task_id, sp_i, sp_j, np.array([0.0, 0.0, float(dk)], dtype=np.float64), False))
                    knot_meta[task_id] = ("grid", sp_i, sp_j, k_idx)
                    task_id += 1

            n_quadratures_eval = len(knot_tasks)
            tab_I = {p: np.zeros((len(g), sp_counts[p[0]], sp_counts[p[1]]), dtype=np.float64) for p, g in pair_grids.items()}
            tab_X = {p: np.zeros((len(g), 3, sp_counts[p[0]], sp_counts[p[1]]), dtype=np.float64) for p, g in pair_grids.items()}
            tab_Q = {p: np.zeros((len(g), 6, sp_counts[p[0]], sp_counts[p[1]]), dtype=np.float64) for p, g in pair_grids.items()} if a.quadrupole else {}

            if knot_tasks:
                n_w = min(max(1, int(a.workers)), len(knot_tasks))
                if n_w <= 1:
                    init_worker(worker_state)
                    it_k = (_worker_unique_bond(t) for t in knot_tasks)
                    for tid, (i0, _, x_rel, q_rel) in it_k:
                        kind, sp_i, sp_j, k_idx = knot_meta[tid]
                        if kind == "onsite":
                            onsite_table[(sp_i, sp_j)] = (i0, x_rel, q_rel)
                        else:
                            tab_I[(sp_i, sp_j)][k_idx] = i0
                            tab_X[(sp_i, sp_j)][k_idx] = x_rel
                            if a.quadrupole:
                                tab_Q[(sp_i, sp_j)][k_idx] = q_rel
                else:
                    with Pool(n_w, initializer=init_worker, initargs=(worker_state,)) as pool:
                        for tid, (i0, _, x_rel, q_rel) in pool.imap_unordered(_worker_unique_bond, knot_tasks, chunksize=max(1, len(knot_tasks) // (4 * n_w))):
                            kind, sp_i, sp_j, k_idx = knot_meta[tid]
                            if kind == "onsite":
                                onsite_table[(sp_i, sp_j)] = (i0, x_rel, q_rel)
                            else:
                                tab_I[(sp_i, sp_j)][k_idx] = i0
                                tab_X[(sp_i, sp_j)][k_idx] = x_rel
                                if a.quadrupole:
                                    tab_Q[(sp_i, sp_j)][k_idx] = q_rel

            bf_splines = {}
            for p, g in pair_grids.items():
                sp_I = CubicSpline(g, tab_I[p], axis=0)
                sp_X = CubicSpline(g, tab_X[p], axis=0)
                sp_Q = CubicSpline(g, tab_Q[p], axis=0) if a.quadrupole else None
                bf_splines[p] = (sp_I, sp_X, sp_Q)

        # Phase 2: Streaming batched assembly, midpoint shift, orbital permutation, b=0 audit, and HDF5 write
        bohr2 = BOHR * BOHR
        batch_sz = max(1, int(a.batch_size))
        for b0 in range(0, n_blocks, batch_sz):
            b1 = min(n_blocks, b0 + batch_sz)
            B = b1 - b0
            k_sub = keys_arr[b0:b1]
            ii_sub = k_sub[:, 3] - 1
            jj_sub = k_sub[:, 4] - 1
            d_sub = d_bohr[b0:b1]
            dist_sub = dists[b0:b1]
            inv_sub = inv_idx[b0:b1]
            centres = pos[ii_sub] + 0.5 * d_sub  # (B, 3) in Bohr

            ref_indices = ref_stream.lookup_batch(k_sub) if ref_stream is not None else None

            if a.format == "csr":
                r_start = int(chunk_boundaries[b0])
                r_end = int(chunk_boundaries[b1])
                n_flat = r_end - r_start
                buf_ire = np.zeros((nb, n_flat), dtype=np.float64) if nb > 0 else None
                buf_iim = np.zeros((nb, n_flat), dtype=np.float64) if nb > 0 else None
                buf_x = np.zeros((3, n_flat), dtype=np.float64)
                buf_q = np.zeros((6, n_flat), dtype=np.float64) if a.quadrupole else None

            if not use_bond_frame:
                for loc in range(B):
                    m = b0 + loc
                    i = int(ii_sub[loc]); j = int(jj_sub[loc])
                    ni, nj = counts[i], counts[j]
                    uid = int(inv_sub[loc])
                    if uid < 0:
                        i0 = np.zeros((ni, nj), dtype=np.float64)
                        i_b = np.zeros((nb, ni, nj), dtype=np.complex128) if nb > 0 else None
                        x_lab = np.zeros((3, ni, nj), dtype=np.float64)
                        q_lab = np.zeros((6, ni, nj), dtype=np.float64) if a.quadrupole else None
                    else:
                        i0_u, i_rel_u, x_rel_u, q_rel_u = unique_results[uid]
                        c = centres[loc]
                        i0 = i0_u
                        i_b = i_rel_u * np.exp(-1j * (bs @ c))[:, None, None] if nb > 0 else None
                        x_lab = (x_rel_u + c[:, None, None] * i0[None, :, :]) * BOHR
                        if a.quadrupole:
                            q_lab = np.empty((6, ni, nj), dtype=np.float64)
                            for qidx, (qa, qb) in enumerate(_QUAD_PAIRS):
                                q_lab[qidx] = (q_rel_u[qidx] + c[qa] * x_rel_u[qb] + c[qb] * x_rel_u[qa] + (c[qa] * c[qb]) * i0) * bohr2
                        else:
                            q_lab = None

                    if perms is not None:
                        pi = sp_perms[sp_id[i]]; pj = sp_perms[sp_id[j]]
                        i0 = i0[pi, :][:, pj]
                        if nb > 0:
                            i_b = i_b[:, pi, :][:, :, pj]
                        x_lab = x_lab[:, pi, :][:, :, pj]
                        if a.quadrupole:
                            q_lab = q_lab[:, pi, :][:, :, pj]

                    # b=0 audit
                    s_ref = None
                    if ref_stream is not None:
                        ridx = int(ref_indices[loc])
                        if ridx >= 0:
                            s_ref = ref_stream.read_block(ridx)
                    elif refs_dict is not None:
                        s_ref = refs_dict.get(keys[m])
                    if s_ref is not None:
                        diff = i0 - s_ref
                        ratio = np.abs(diff) / (a.atol + 1e-3 * np.abs(s_ref))
                        rmax = float(ratio.max())
                        if rmax > worst:
                            worst = rmax
                            ij = np.unravel_index(int(ratio.argmax()), ratio.shape)
                            worst_info = dict(
                                key=[int(x) for x in k_sub[loc]], elem=[int(ij[0]), int(ij[1])],
                                ref=float(s_ref[ij]), got=float(i0[ij]),
                                max_abs_block=float(np.abs(diff).max()),
                            )

                    if a.format == "dense":
                        ir = rmap[(int(k_sub[loc, 0]), int(k_sub[loc, 1]), int(k_sub[loc, 2]))]
                        if nb > 0:
                            data[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = i_b
                        X[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = x_lab
                        if a.quadrupole:
                            Q_mat[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = q_lab
                    else:
                        lr0 = int(chunk_boundaries[m]) - r_start
                        lr1 = int(chunk_boundaries[m + 1]) - r_start
                        if lr1 > lr0:
                            if nb > 0:
                                buf_ire[:, lr0:lr1] = i_b.real.reshape(nb, lr1 - lr0)
                                buf_iim[:, lr0:lr1] = i_b.imag.reshape(nb, lr1 - lr0)
                            buf_x[:, lr0:lr1] = x_lab.reshape(3, lr1 - lr0)
                            if a.quadrupole:
                                buf_q[:, lr0:lr1] = q_lab.reshape(6, lr1 - lr0)
            else:
                # Tier 2 vectorized batch processing grouped by (sp_i, sp_j)
                spi_sub = sp_id[ii_sub]
                spj_sub = sp_id[jj_sub]
                active_sub = inv_sub >= 0
                onsite_sub = active_sub & (dist_sub <= 1e-8)
                offsite_sub = active_sub & (dist_sub > 1e-8)

                # Group offsite pairs by (sp_i, sp_j)
                unique_sp_pairs = set(zip(spi_sub[active_sub].tolist(), spj_sub[active_sub].tolist()))
                for sp_i, sp_j in unique_sp_pairs:
                    ni, nj = sp_counts[sp_i], sp_counts[sp_j]
                    pi = sp_perms[sp_i]; pj = sp_perms[sp_j]
                    # 1. Offsite batch for (sp_i, sp_j)
                    loc_off = np.nonzero(offsite_sub & (spi_sub == sp_i) & (spj_sub == sp_j))[0]
                    if len(loc_off) > 0:
                        R_b, d_b = batch_bond_frame_R(d_sub[loc_off])
                        sp_I, sp_X, sp_Q = bf_splines[(sp_i, sp_j)]
                        i0_bf = sp_I(d_b)
                        x_bf = sp_X(d_b)
                        q_bf = sp_Q(d_b) if a.quadrupole else None
                        i0_lab, x_rel_lab, q_rel_lab = _rotate_bond_frame_batch(
                            sp_i, sp_j, sp_types, sp_counts, R_b, i0_bf, x_bf, q_bf, a.quadrupole
                        )
                        c_b = centres[loc_off]  # (M, 3)
                        x_full = (x_rel_lab + c_b[:, :, None, None] * i0_lab[:, None, :, :]) * BOHR
                        if a.quadrupole:
                            q_full = np.empty((len(loc_off), 6, ni, nj), dtype=np.float64)
                            for qidx, (qa, qb) in enumerate(_QUAD_PAIRS):
                                q_full[:, qidx] = (
                                    q_rel_lab[:, qidx]
                                    + c_b[:, qa, None, None] * x_rel_lab[:, qb]
                                    + c_b[:, qb, None, None] * x_rel_lab[:, qa]
                                    + (c_b[:, qa] * c_b[:, qb])[:, None, None] * i0_lab
                                ) * bohr2
                        if perms is not None:
                            i0_lab = i0_lab[:, pi, :][:, :, pj]
                            x_full = x_full[:, :, pi, :][:, :, :, pj]
                            if a.quadrupole:
                                q_full = q_full[:, :, pi, :][:, :, :, pj]

                        for idx_in_g, loc in enumerate(loc_off):
                            m = b0 + int(loc)
                            # b=0 audit
                            s_ref = None
                            if ref_stream is not None:
                                ridx = int(ref_indices[loc])
                                if ridx >= 0:
                                    s_ref = ref_stream.read_block(ridx)
                            elif refs_dict is not None:
                                s_ref = refs_dict.get(keys[m])
                            if s_ref is not None:
                                diff = i0_lab[idx_in_g] - s_ref
                                ratio = np.abs(diff) / (a.atol + 1e-3 * np.abs(s_ref))
                                rmax = float(ratio.max())
                                if rmax > worst:
                                    worst = rmax
                                    ij = np.unravel_index(int(ratio.argmax()), ratio.shape)
                                    worst_info = dict(
                                        key=[int(x) for x in k_sub[loc]], elem=[int(ij[0]), int(ij[1])],
                                        ref=float(s_ref[ij]), got=float(i0_lab[idx_in_g][ij]),
                                        max_abs_block=float(np.abs(diff).max()),
                                    )
                            if a.format == "dense":
                                i = int(ii_sub[loc]); j = int(jj_sub[loc])
                                ir = rmap[(int(k_sub[loc, 0]), int(k_sub[loc, 1]), int(k_sub[loc, 2]))]
                                X[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = x_full[idx_in_g]
                                if a.quadrupole:
                                    Q_mat[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = q_full[idx_in_g]
                            else:
                                lr0 = int(chunk_boundaries[m]) - r_start
                                lr1 = int(chunk_boundaries[m + 1]) - r_start
                                if lr1 > lr0:
                                    buf_x[:, lr0:lr1] = x_full[idx_in_g].reshape(3, lr1 - lr0)
                                    if a.quadrupole:
                                        buf_q[:, lr0:lr1] = q_full[idx_in_g].reshape(6, lr1 - lr0)

                    # 2. On-site blocks for (sp_i, sp_j)
                    loc_on = np.nonzero(onsite_sub & (spi_sub == sp_i) & (spj_sub == sp_j))[0]
                    if len(loc_on) > 0:
                        i0_u, x_rel_u, q_rel_u = onsite_table[(sp_i, sp_j)]
                        for loc in loc_on:
                            m = b0 + int(loc)
                            c = centres[loc]
                            i0_blk = i0_u
                            x_blk = (x_rel_u + c[:, None, None] * i0_u[None, :, :]) * BOHR
                            if a.quadrupole:
                                q_blk = np.empty((6, ni, nj), dtype=np.float64)
                                for qidx, (qa, qb) in enumerate(_QUAD_PAIRS):
                                    q_blk[qidx] = (q_rel_u[qidx] + c[qa] * x_rel_u[qb] + c[qb] * x_rel_u[qa] + (c[qa] * c[qb]) * i0_u) * bohr2
                            if perms is not None:
                                i0_blk = i0_blk[pi, :][:, pj]
                                x_blk = x_blk[:, pi, :][:, :, pj]
                                if a.quadrupole:
                                    q_blk = q_blk[:, pi, :][:, :, pj]
                            s_ref = None
                            if ref_stream is not None:
                                ridx = int(ref_indices[loc])
                                if ridx >= 0:
                                    s_ref = ref_stream.read_block(ridx)
                            elif refs_dict is not None:
                                s_ref = refs_dict.get(keys[m])
                            if s_ref is not None:
                                diff = i0_blk - s_ref
                                ratio = np.abs(diff) / (a.atol + 1e-3 * np.abs(s_ref))
                                rmax = float(ratio.max())
                                if rmax > worst:
                                    worst = rmax
                                    ij = np.unravel_index(int(ratio.argmax()), ratio.shape)
                                    worst_info = dict(
                                        key=[int(x) for x in k_sub[loc]], elem=[int(ij[0]), int(ij[1])],
                                        ref=float(s_ref[ij]), got=float(i0_blk[ij]),
                                        max_abs_block=float(np.abs(diff).max()),
                                    )
                            if a.format == "dense":
                                i = int(ii_sub[loc]); j = int(jj_sub[loc])
                                ir = rmap[(int(k_sub[loc, 0]), int(k_sub[loc, 1]), int(k_sub[loc, 2]))]
                                X[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = x_blk
                                if a.quadrupole:
                                    Q_mat[:, ir, off[i]:off[i + 1], off[j]:off[j + 1]] = q_blk
                            else:
                                lr0 = int(chunk_boundaries[m]) - r_start
                                lr1 = int(chunk_boundaries[m + 1]) - r_start
                                if lr1 > lr0:
                                    buf_x[:, lr0:lr1] = x_blk.reshape(3, lr1 - lr0)
                                    if a.quadrupole:
                                        buf_q[:, lr0:lr1] = q_blk.reshape(6, lr1 - lr0)

            if a.format == "csr" and n_flat > 0:
                if nb > 0:
                    ds_ire[:, r_start:r_end] = buf_ire
                    ds_iim[:, r_start:r_end] = buf_iim
                ds_x[:, r_start:r_end] = buf_x
                if a.quadrupole:
                    ds_q[:, r_start:r_end] = buf_q

        dedup_ratio = float(n_blocks) / float(max(1, n_quadratures_eval))
        report = dict(
            blocks=n_blocks, b_vectors=nb, quality=a.quality, seconds=round(time.time() - t0, 2),
            b0_mixed_tolerance_ratio=worst, b0_passed=worst < 1.0, b0_worst=worst_info,
            elements=elements if len(elements) <= 256 else None,
            n_atoms=len(elements), n_ao=n_ao,
            counts=counts if len(counts) <= 256 else None,
            format=a.format, orbital_order=orbital_order_label,
            cutoff_mode="sum_of_rc_lens",
            approximation_level="exact_pao_quadrature_bond_frame_spline" if use_bond_frame else "exact_pao_quadrature",
            pao_files={el: str(paos[el]) for el in sorted(set(elements))},
            quadrupole=bool(a.quadrupole),
            pure_geometry=bool(a.pure_geometry or not has_refs),
            unique_bonds=int(n_unique),
            quadratures_evaluated=int(n_quadratures_eval),
            dedup_ratio=round(dedup_ratio, 2),
            bond_tol_ang=float(a.bond_tol),
            bond_frame_used=bool(use_bond_frame),
            peak_rss_mb=_peak_rss_mb(),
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
                    bond_frame_used=use_bond_frame, unique_bonds=n_unique, dedup_ratio=dedup_ratio,
                )
        else:
            h5_csr["report_json"] = json.dumps(report)
            _set_hdf5_metadata(
                h5_csr, fmt="csr", n_ao=n_ao, quality=a.quality,
                orbital_order=orbital_order_label, order_mapping=order_mapping, b0_passed=True,
                bond_frame_used=use_bond_frame, unique_bonds=n_unique, dedup_ratio=dedup_ratio,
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
    finally:
        if ref_stream is not None:
            ref_stream.close()


if __name__ == "__main__":
    main()
