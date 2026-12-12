"""Unified DeepH v0 / DeepH v1 / NPZ adapter, validator, spin classifier, and DeepH-dock bridge."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from ..ir import (
    AWError,
    ERR_DOCK_UNAVAILABLE,
    ERR_INPUT_FORMAT,
    ERR_INPUT_INVALID,
    ERR_NON_HERMITIAN,
    ERR_S_NOT_PD,
    ERR_USAGE,
    OrbitalShell,
    SpinMode,
    TightBindingIR,
)

try:
    import h5py  # type: ignore

    HAS_H5PY = True
except ImportError:  # pragma: no cover - tested via monkeypatch
    h5py = None
    HAS_H5PY = False


def read_complex_array(arr: Any) -> np.ndarray:
    """Read real/complex HDF5 dataset, including DeepH compound {'r', 'i'} dtypes."""
    data = np.asarray(arr[...])
    if data.dtype.names:
        names = set(data.dtype.names)
        if {"r", "i"}.issubset(names):
            return np.asarray(data["r"], dtype=np.float64) + 1j * np.asarray(data["i"], dtype=np.float64)
        if {"real", "imag"}.issubset(names):
            return np.asarray(data["real"], dtype=np.float64) + 1j * np.asarray(data["imag"], dtype=np.float64)
        raise AWError(ERR_INPUT_FORMAT, f"Unsupported compound HDF5 dtype fields: {data.dtype.names}")
    return np.asarray(data, dtype=np.complex128)


def build_orbital_positions(site_positions: np.ndarray, counts: list[int]) -> np.ndarray:
    """Expand per-atom (3, n_atoms) coordinates to (3, n_ao)."""
    pos = np.asarray(site_positions, dtype=np.float64)
    if pos.shape[0] != 3 and pos.shape[1] == 3:
        pos = pos.T
    if pos.shape != (3, len(counts)):
        raise AWError(
            ERR_INPUT_INVALID,
            f"site_positions shape {pos.shape} incompatible with {len(counts)} atoms",
        )
    cols = [np.repeat(pos[:, a : a + 1], c, axis=1) for a, c in enumerate(counts)]
    return np.hstack(cols) if cols else np.zeros((3, 0), dtype=np.float64)


def _check_for_shards(directory: Path) -> None:
    shards = sorted(
        p.name
        for p in directory.iterdir()
        if p.is_file()
        and p.name.endswith(".h5")
        and ("_part" in p.name)
        and (p.name.startswith("hamiltonian") or p.name.startswith("overlap"))
    )
    if shards:
        raise AWError(
            ERR_INPUT_FORMAT,
            f"Split DeepH H(R)/S(R) shards (split_hkb) detected in {directory}: {shards[:4]}",
            hint="Merge shards before Wannierization (e.g. via `dock convert deeph merge` or DeepH-pack merge utility).",
        )


def _parse_orbital_shells_from_lists(
    species_per_atom: list[str],
    ls_per_atom: list[list[int]],
    counts: list[int],
    spinful: bool,
) -> list[OrbitalShell]:
    shells: list[OrbitalShell] = []
    mult = 2 if spinful else 1
    if len(ls_per_atom) == len(counts) and all(
        mult * sum(2 * l + 1 for l in ls_per_atom[a]) == counts[a] for a in range(len(counts))
    ):
        pos = 0
        for a, count in enumerate(counts):
            if spinful:
                h_atom = count // 2
                for s_blk, s_label in ((0, "up"), (1, "dn")):
                    p_loc = pos + s_blk * h_atom
                    for si, l_val in enumerate(ls_per_atom[a], start=1):
                        dim = 2 * l_val + 1
                        shells.append(
                            OrbitalShell(
                                atom=a + 1,
                                species=species_per_atom[a],
                                l=int(l_val),
                                shell_in_atom=si,
                                start=p_loc,
                                stop=p_loc + dim,
                                spin=s_label,
                            )
                        )
                        p_loc += dim
                pos += count
            else:
                for si, l_val in enumerate(ls_per_atom[a], start=1):
                    dim = 2 * l_val + 1
                    shells.append(
                        OrbitalShell(
                            atom=a + 1,
                            species=species_per_atom[a],
                            l=int(l_val),
                            shell_in_atom=si,
                            start=pos,
                            stop=pos + dim,
                            spin=None,
                        )
                    )
                    pos += dim
        return shells

    pos = 0
    for a, count in enumerate(counts):
        shells.append(
            OrbitalShell(
                atom=a + 1,
                species=f"atom{a + 1}",
                l=-1,
                shell_in_atom=1,
                start=pos,
                stop=pos + count,
                spin=None,
            )
        )
        pos += count
    return shells


def _normalize_v1_pairs_and_shapes(pairs: np.ndarray, bounds: np.ndarray, shapes: np.ndarray, entries_len: int, path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = np.asarray(pairs, dtype=np.int64)
    bounds = np.asarray(bounds, dtype=np.int64).ravel()
    shapes = np.asarray(shapes, dtype=np.int64)
    # Accept either Python (n_blocks, 5)/(n_blocks, 2) or Julia (5, n_blocks)/(2, n_blocks)
    if pairs.ndim != 2:
        raise AWError(ERR_INPUT_FORMAT, f"Invalid atom_pairs ndim={pairs.ndim} in {path}")
    if pairs.shape[0] == 5 and pairs.shape[1] != 5:
        pairs = pairs.T
    elif pairs.shape[1] != 5 and pairs.shape[0] != 5:
        raise AWError(ERR_INPUT_FORMAT, f"Invalid atom_pairs shape {pairs.shape} in {path}")

    n_blocks = pairs.shape[0]
    if len(bounds) != n_blocks + 1:
        raise AWError(ERR_INPUT_FORMAT, f"Invalid chunk_boundaries length {len(bounds)} != {n_blocks + 1} in {path}")
    if bounds[0] != 0 or bounds[-1] != entries_len:
        raise AWError(ERR_INPUT_FORMAT, f"Invalid chunk_boundaries endpoints [{bounds[0]}, {bounds[-1]}] vs entries={entries_len} in {path}")
    if shapes.ndim != 2:
        raise AWError(ERR_INPUT_FORMAT, f"Invalid chunk_shapes ndim={shapes.ndim} in {path}")
    if shapes.shape == (2, n_blocks) and shapes.shape != (n_blocks, 2):
        shapes = shapes.T
    elif shapes.shape != (n_blocks, 2):
        raise AWError(ERR_INPUT_FORMAT, f"Invalid chunk_shapes shape {shapes.shape} in {path}")
    return pairs, bounds, shapes


def _assemble_v1_sparse_blocks(
    pairs: np.ndarray,
    bounds: np.ndarray,
    shapes: np.ndarray,
    entries_1d: np.ndarray,
    orbital_counts: list[int],
    spinful: bool,
    *,
    overlap: bool = False,
    path: str = "",
) -> dict[tuple[int, int, int], sp.csc_matrix]:
    entries_1d = np.asarray(entries_1d, dtype=np.complex128).ravel()
    pairs, bounds, shapes = _normalize_v1_pairs_and_shapes(pairs, bounds, shapes, len(entries_1d), path)
    counts = [c * (2 if spinful else 1) for c in orbital_counts]
    starts = np.cumsum([0] + counts)
    n_ao = int(starts[-1])

    by_cell: dict[tuple[int, int, int], list[int]] = {}
    for k in range(pairs.shape[0]):
        r = (int(pairs[k, 0]), int(pairs[k, 1]), int(pairs[k, 2]))
        by_cell.setdefault(r, []).append(k)

    blocks: dict[tuple[int, int, int], sp.csc_matrix] = {}
    for r, keys in by_cell.items():
        k0 = keys[0]
        i0, j0 = int(pairs[k0, 3]), int(pairs[k0, 4])
        if not (0 <= i0 < len(counts) and 0 <= j0 < len(counts)):
            raise AWError(ERR_INPUT_FORMAT, f"Atom index out of range ({i0}, {j0}) in {path}")
        already_doubled = bool(spinful and overlap and tuple(shapes[k0]) == (counts[i0], counts[j0]))
        copies = 2 if (spinful and overlap and not already_doubled) else 1

        rows: list[int] = []
        cols: list[int] = []
        vals: list[complex] = []
        seen_pairs: set[tuple[int, int]] = set()
        for k in keys:
            i, j = int(pairs[k, 3]), int(pairs[k, 4])
            if (i, j) in seen_pairs:
                raise AWError(ERR_INPUT_FORMAT, f"Duplicate DeepH atom pair ({i}, {j}) in cell {r} in {path}")
            seen_pairs.add((i, j))
            nr, nc = int(shapes[k, 0]), int(shapes[k, 1])
            expected = (counts[i] // copies, counts[j] // copies)
            if (nr, nc) != expected or nr * nc != int(bounds[k + 1] - bounds[k]):
                raise AWError(
                    ERR_INPUT_FORMAT,
                    f"Invalid DeepH block {k} shape {(nr, nc)} (expected {expected}) in {path}",
                )
            blk = entries_1d[bounds[k] : bounds[k + 1]].reshape(nr, nc)
            for s in range(copies):
                r_off = int(starts[i]) + s * nr
                c_off = int(starts[j]) + s * nc
                rr, cc = np.meshgrid(
                    np.arange(r_off, r_off + nr, dtype=np.int64),
                    np.arange(c_off, c_off + nc, dtype=np.int64),
                    indexing="ij",
                )
                rows.append(rr.ravel())
                cols.append(cc.ravel())
                vals.append(blk.ravel())
        if rows:
            mat = sp.csc_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n_ao, n_ao),
                dtype=np.complex128,
            )
            mat.eliminate_zeros()
        else:
            mat = sp.csc_matrix((n_ao, n_ao), dtype=np.complex128)
        blocks[r] = mat
    return blocks


def _parse_poscar(poscar_path: Path, elements_orbital_map: dict[str, list[int]]) -> tuple[np.ndarray, np.ndarray, list[str], list[list[int]]]:
    lines = poscar_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 9:
        raise AWError(ERR_INPUT_FORMAT, f"POSCAR too short in {poscar_path}")
    scale = float(lines[1].split()[0])
    lat_rows = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)], dtype=np.float64)
    # Column-oriented direct lattice matrix A_col: columns are a1, a2, a3
    lattice = lat_rows.T
    if scale < 0:
        scale = float(np.cbrt(-scale / abs(np.linalg.det(lattice))))
    lattice = lattice * scale
    elements = lines[5].split()
    amounts = [int(x) for x in lines[6].split()]
    if len(elements) != len(amounts):
        raise AWError(ERR_INPUT_FORMAT, f"POSCAR element/count mismatch in {poscar_path}")
    species_per_atom: list[str] = []
    ls_per_atom: list[list[int]] = []
    for el, amt in zip(elements, amounts):
        if el not in elements_orbital_map:
            raise AWError(ERR_INPUT_FORMAT, f"Element '{el}' missing from info.json elements_orbital_map")
        for _ in range(amt):
            species_per_atom.append(el)
            ls_per_atom.append([int(l_val) for l_val in elements_orbital_map[el]])

    n_atoms = len(species_per_atom)
    mode_idx = 8 if lines[7].strip().lower().startswith("s") else 7
    mode_char = lines[mode_idx].strip().lower()
    if len(lines) < mode_idx + 1 + n_atoms:
        raise AWError(ERR_INPUT_FORMAT, f"POSCAR missing atomic coordinates in {poscar_path}")
    coords = np.array(
        [[float(x) for x in lines[mode_idx + 1 + a].split()[:3]] for a in range(n_atoms)],
        dtype=np.float64,
    ).T  # shape (3, n_atoms)
    if mode_char.startswith("d"):
        site_positions = lattice @ coords
    else:
        site_positions = scale * coords
    return lattice, site_positions, species_per_atom, ls_per_atom


def save_ir_npz(ir: TightBindingIR, out_dir: str | Path) -> Path:
    """Serialize TightBindingIR into an h5py-free `.npz` + JSON interchange directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "counts": np.asarray(ir.counts, dtype=np.int64),
        "lattice": np.asarray(ir.lattice, dtype=np.float64),
        "rlat": np.asarray(ir.rlat, dtype=np.float64),
        "orbital_positions": np.asarray(ir.orbital_positions, dtype=np.float64),
        "site_positions": np.asarray(ir.site_positions, dtype=np.float64),
        "H_cells": np.asarray(list(ir.H_R.keys()), dtype=np.int64),
        "H_blocks": np.asarray([ir.H_R[r].toarray() for r in ir.H_R], dtype=np.complex128),
        "S_cells": np.asarray(list(ir.S_R.keys()), dtype=np.int64),
        "S_blocks": np.asarray([ir.S_R[r].toarray() for r in ir.S_R], dtype=np.complex128),
    }
    if ir.R_pos is not None:
        pos_cells = list(ir.R_pos[0].keys())
        arrays["pos_cells"] = np.asarray(pos_cells, dtype=np.int64)
        for axis in range(3):
            arrays[f"pos_blocks_{axis}"] = np.asarray([ir.R_pos[axis][r].toarray() for r in pos_cells], dtype=np.complex128)
    if ir.spin_R is not None:
        sp_cells = list(ir.spin_R[0].keys())
        arrays["spin_cells"] = np.asarray(sp_cells, dtype=np.int64)
        for axis in range(3):
            arrays[f"spin_blocks_{axis}"] = np.asarray([ir.spin_R[axis][r].toarray() for r in sp_cells], dtype=np.complex128)
    npz_path = out / "deeph_ir.npz"
    np.savez(npz_path, **arrays)
    meta = {
        "n_ao": int(ir.n_ao),
        "spinful": bool(ir.spinful),
        "orthogonal_basis": bool(ir.orthogonal_basis),
        "fermi_energy_eV": ir.fermi_energy_eV,
        "n_valence": ir.n_valence,
        "source_format": ir.source_format,
        "shells": [
            {
                "atom": sh.atom,
                "species": sh.species,
                "l": sh.l,
                "shell_in_atom": sh.shell_in_atom,
                "start": sh.start,
                "stop": sh.stop,
                "spin": sh.spin,
            }
            for sh in ir.shells
        ],
        "metadata": ir.metadata,
    }
    (out / "ir_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path


def load_ir_npz(directory: str | Path) -> TightBindingIR:
    """Load TightBindingIR from `.npz` + JSON interchange bundle (works without h5py)."""
    d = Path(directory)
    npz_path = d / "deeph_ir.npz"
    meta_path = d / "ir_meta.json"
    if not npz_path.is_file() or not meta_path.is_file():
        raise AWError(ERR_INPUT_FORMAT, f"Missing deeph_ir.npz or ir_meta.json in {d}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        counts = [int(x) for x in data["counts"].tolist()]
        lattice = np.asarray(data["lattice"], dtype=np.float64)
        rlat = np.asarray(data["rlat"], dtype=np.float64)
        orbital_positions = np.asarray(data["orbital_positions"], dtype=np.float64)
        site_positions = np.asarray(data["site_positions"], dtype=np.float64)
        H_R = {
            tuple(int(x) for x in r): sp.csc_matrix(blk)
            for r, blk in zip(data["H_cells"], data["H_blocks"])
        }
        S_R = {
            tuple(int(x) for x in r): sp.csc_matrix(blk)
            for r, blk in zip(data["S_cells"], data["S_blocks"])
        }
        R_pos = None
        if "pos_cells" in data.files:
            pcells = [tuple(int(x) for x in r) for r in data["pos_cells"]]
            R_pos = tuple(
                {r: sp.csc_matrix(blk) for r, blk in zip(pcells, data[f"pos_blocks_{ax}"])}
                for ax in range(3)
            )
        spin_R = None
        if "spin_cells" in data.files:
            scells = [tuple(int(x) for x in r) for r in data["spin_cells"]]
            spin_R = tuple(
                {r: sp.csc_matrix(blk) for r, blk in zip(scells, data[f"spin_blocks_{ax}"])}
                for ax in range(3)
            )
    shells = [OrbitalShell(**s) for s in meta.get("shells", [])]
    return TightBindingIR(
        n_ao=int(meta["n_ao"]),
        counts=counts,
        lattice=lattice,
        rlat=rlat,
        orbital_positions=orbital_positions,
        site_positions=site_positions,
        H_R=H_R,
        S_R=S_R,
        R_pos=R_pos,
        spin_R=spin_R,
        spinful=bool(meta.get("spinful", False)),
        orthogonal_basis=bool(meta.get("orthogonal_basis", False)),
        fermi_energy_eV=meta.get("fermi_energy_eV"),
        n_valence=meta.get("n_valence"),
        shells=shells,
        source_format=str(meta.get("source_format", "npz_ir")),
        source_dir=str(d),
        metadata=meta.get("metadata", {}),
    )


class DeepHAdapter:
    """Unified loader for DeepH v0, DeepH v1 (DeepH-pack), and `.npz`/JSON IR bundles."""

    @staticmethod
    def detect_format(directory: str | Path) -> str:
        d = Path(directory)
        if not d.is_dir():
            raise AWError(ERR_INPUT_INVALID, f"Input path is not a directory: {d}")
        _check_for_shards(d)
        if (d / "POSCAR").is_file() and (
            (d / "hamiltonian.h5").is_file()
            or (d / "hamiltonian_pred.h5").is_file()
            or (d / "hamiltonian.npz").is_file()
        ):
            return "deeph_v1"
        if (d / "orbital_types.dat").is_file() and (
            (d / "hamiltonians.h5").is_file()
            or (d / "hamiltonians_pred.h5").is_file()
            or (d / "hamiltonians.npz").is_file()
        ):
            return "deeph_v0"
        if (d / "deeph_ir.npz").is_file() and (d / "ir_meta.json").is_file():
            return "npz_ir"
        raise AWError(
            ERR_INPUT_FORMAT,
            f"Unrecognized DeepH directory layout in {d}",
            hint="Expected DeepH v0 (orbital_types.dat + hamiltonians*.h5), DeepH v1 (POSCAR + hamiltonian*.h5), or deeph_ir.npz.",
        )

    @classmethod
    def load(cls, directory: str | Path) -> TightBindingIR:
        d = Path(directory)
        fmt = cls.detect_format(d)
        if fmt == "npz_ir":
            return load_ir_npz(d)
        if fmt == "deeph_v1":
            return cls._load_v1(d)
        return cls._load_v0(d)

    @staticmethod
    def _require_h5py(path: Path) -> Any:
        if not HAS_H5PY or h5py is None:
            raise AWError(
                ERR_INPUT_FORMAT,
                f"Cannot read HDF5 file {path.name} because h5py is not installed",
                hint="Install h5py (`pip install h5py`) or provide a `.npz`/JSON bundle.",
            )
        return h5py

    @classmethod
    def _load_v0(cls, d: Path) -> TightBindingIR:
        info_path = d / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        spinful = bool(info.get("isspinful", info.get("spinful", False)))
        orthogonal = bool(info.get("isorthogonal", info.get("orthogonal_basis", False)))

        orb_lines = [ln.strip() for ln in (d / "orbital_types.dat").read_text(encoding="utf-8").splitlines() if ln.strip()]
        ls_per_atom = [[int(x) for x in ln.split()] for ln in orb_lines]
        orbital_counts = [sum(2 * l_val + 1 for l_val in t) for t in ls_per_atom]
        counts = [c * (2 if spinful else 1) for c in orbital_counts]
        n_ao = sum(counts)
        starts = np.cumsum([0] + counts)

        elem_path = d / "element.dat"
        if elem_path.is_file():
            elems = [ln.strip() for ln in elem_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            species_per_atom = elems if len(elems) == len(counts) else [f"atom{i + 1}" for i in range(len(counts))]
        else:
            species_per_atom = [f"atom{i + 1}" for i in range(len(counts))]

        rlat = np.loadtxt(d / "rlat.dat", dtype=np.float64).reshape(3, 3)
        lat_path = d / "lat.dat"
        if lat_path.is_file():
            lat_raw = np.loadtxt(lat_path, dtype=np.float64).reshape(3, 3)
            if np.allclose(rlat.T @ lat_raw, 2.0 * np.pi * np.eye(3), atol=1e-5):
                lattice = lat_raw
            elif np.allclose(rlat.T @ lat_raw.T, 2.0 * np.pi * np.eye(3), atol=1e-5):
                lattice = lat_raw.T
            else:
                lattice = lat_raw
        else:
            lattice = 2.0 * np.pi * np.linalg.inv(rlat).T

        site_raw = np.loadtxt(d / "site_positions.dat", dtype=np.float64)
        site_raw = np.atleast_2d(site_raw)
        if site_raw.shape == (len(counts), 3) and len(counts) != 3:
            site_positions = site_raw.T
        elif site_raw.shape == (3, len(counts)):
            site_positions = site_raw
        elif site_raw.shape[1] == 3:
            site_positions = site_raw.T
        else:
            site_positions = site_raw
        orb_pos = build_orbital_positions(site_positions, counts)

        # Load H(R) and S(R)
        H_R: dict[tuple[int, int, int], sp.csc_matrix] = {}
        S_R: dict[tuple[int, int, int], sp.csc_matrix] = {}

        if (d / "hamiltonians.npz").is_file() and not (d / "hamiltonians_pred.h5").is_file() and not (d / "hamiltonians.h5").is_file():
            H_dense: dict[tuple[int, int, int], np.ndarray] = {}
            with np.load(d / "hamiltonians.npz") as hf:
                for key in hf.files:
                    v = json.loads(key)
                    r = (int(v[0]), int(v[1]), int(v[2]))
                    i, j = int(v[3]) - 1, int(v[4]) - 1
                    mat = H_dense.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
                    mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = np.asarray(hf[key], dtype=np.complex128)
            H_R = {r: sp.csc_matrix(m) for r, m in H_dense.items()}
            if orthogonal:
                S_R = {(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")}
            else:
                S_dense: dict[tuple[int, int, int], np.ndarray] = {}
                with np.load(d / "overlaps.npz") as sf:
                    for key in sf.files:
                        v = json.loads(key)
                        r = (int(v[0]), int(v[1]), int(v[2]))
                        i, j = int(v[3]) - 1, int(v[4]) - 1
                        blk = np.asarray(sf[key], dtype=np.complex128)
                        if spinful and blk.shape == (counts[i] // 2, counts[j] // 2):
                            blk = la.block_diag(blk, blk)
                        mat = S_dense.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
                        mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = blk
                S_R = {r: sp.csc_matrix(m) for r, m in S_dense.items()}
        else:
            hname = "hamiltonians_pred.h5" if (d / "hamiltonians_pred.h5").is_file() else "hamiltonians.h5"
            h_path = d / hname
            h5 = cls._require_h5py(h_path)
            H_dense = {}
            with h5.File(h_path, "r") as hf:
                for key in hf.keys():
                    v = json.loads(key)
                    r = (int(v[0]), int(v[1]), int(v[2]))
                    i, j = int(v[3]) - 1, int(v[4]) - 1
                    blk = read_complex_array(hf[key])
                    mat = H_dense.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
                    mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = blk
            H_R = {r: sp.csc_matrix(m) for r, m in H_dense.items()}

            if orthogonal:
                S_R = {(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")}
            else:
                s_path = d / "overlaps.h5"
                if not s_path.is_file():
                    raise AWError(ERR_INPUT_FORMAT, f"Missing overlaps.h5 in non-orthogonal DeepH v0 dir {d}")
                S_dense = {}
                with h5.File(s_path, "r") as sf:
                    for key in sf.keys():
                        v = json.loads(key)
                        r = (int(v[0]), int(v[1]), int(v[2]))
                        i, j = int(v[3]) - 1, int(v[4]) - 1
                        blk = read_complex_array(sf[key])
                        if spinful and blk.shape == (counts[i] // 2, counts[j] // 2):
                            blk = la.block_diag(blk, blk)
                        mat = S_dense.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
                        mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = blk
                S_R = {r: sp.csc_matrix(m) for r, m in S_dense.items()}

        shells = _parse_orbital_shells_from_lists(species_per_atom, ls_per_atom, counts, spinful)
        ef = info.get("fermi_level", info.get("fermi_energy_eV"))
        n_val = info.get("n_valence", info.get("occupation"))
        return TightBindingIR(
            n_ao=n_ao,
            counts=counts,
            lattice=lattice,
            rlat=rlat,
            orbital_positions=orb_pos,
            site_positions=site_positions,
            H_R=H_R,
            S_R=S_R,
            R_pos=None,
            spinful=spinful,
            orthogonal_basis=orthogonal,
            fermi_energy_eV=float(ef) if ef is not None else None,
            n_valence=int(n_val) if n_val is not None else None,
            shells=shells,
            source_format="deeph_v0",
            source_dir=str(d),
            metadata={"info": info},
        )

    @classmethod
    def _read_v1_csr_file(cls, path: Path, orbital_counts: list[int], spinful: bool, *, overlap: bool = False) -> dict[tuple[int, int, int], sp.csc_matrix]:
        h5 = cls._require_h5py(path)
        with h5.File(path, "r") as f:
            pairs = f["atom_pairs"][:]
            bounds = f["chunk_boundaries"][:]
            shapes = f["chunk_shapes"][:]
            entries = read_complex_array(f["entries"])
        return _assemble_v1_sparse_blocks(
            pairs, bounds, shapes, entries, orbital_counts, spinful, overlap=overlap, path=str(path)
        )

    @classmethod
    def _read_v1_position_file(cls, path: Path, orbital_counts: list[int], spinful: bool) -> tuple[dict[tuple[int, int, int], sp.csc_matrix], ...]:
        h5 = cls._require_h5py(path)
        with h5.File(path, "r") as f:
            pairs = f["atom_pairs"][:]
            bounds = f["chunk_boundaries"][:]
            shapes = f["chunk_shapes"][:]
            entries = read_complex_array(f["entries"])
        if entries.ndim != 2:
            raise AWError(ERR_INPUT_FORMAT, f"Expected 2D entries in {path}, got shape {entries.shape}")
        if entries.shape[1] == 3:
            comps = (entries[:, 0], entries[:, 1], entries[:, 2])
        elif entries.shape[0] == 3:
            comps = (entries[0, :], entries[1, :], entries[2, :])
        else:
            raise AWError(ERR_INPUT_FORMAT, f"Expected 3 Cartesian components in {path}, got shape {entries.shape}")
        return tuple(
            _assemble_v1_sparse_blocks(pairs, bounds, shapes, comp, orbital_counts, spinful, overlap=True, path=str(path))
            for comp in comps
        )

    @classmethod
    def _load_v1(cls, d: Path) -> TightBindingIR:
        info_path = d / "info.json"
        if not info_path.is_file():
            raise AWError(ERR_INPUT_FORMAT, f"DeepH v1 directory {d} missing info.json")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if "elements_orbital_map" not in info:
            raise AWError(ERR_INPUT_FORMAT, f"DeepH v1 info.json missing elements_orbital_map in {d}")

        lattice, site_positions, species_per_atom, ls_per_atom = _parse_poscar(
            d / "POSCAR", info["elements_orbital_map"]
        )
        rlat = 2.0 * np.pi * np.linalg.inv(lattice).T
        orbital_counts = [sum(2 * l_val + 1 for l_val in ls) for ls in ls_per_atom]
        if "atoms_quantity" in info and len(orbital_counts) != int(info["atoms_quantity"]):
            raise AWError(ERR_INPUT_FORMAT, "POSCAR atom count disagrees with info.json atoms_quantity")
        if "orbits_quantity" in info and sum(orbital_counts) != int(info["orbits_quantity"]):
            raise AWError(ERR_INPUT_FORMAT, "POSCAR orbital count disagrees with info.json orbits_quantity")

        spinful = bool(info.get("spinful", info.get("isspinful", False)))
        orthogonal = bool(info.get("orthogonal_basis", info.get("isorthogonal", False)))
        counts = [c * (2 if spinful else 1) for c in orbital_counts]
        n_ao = sum(counts)
        orb_pos = build_orbital_positions(site_positions, counts)

        if (d / "hamiltonian.npz").is_file() and not (d / "hamiltonian_pred.h5").is_file() and not (d / "hamiltonian.h5").is_file():
            with np.load(d / "hamiltonian.npz") as hf:
                H_R = _assemble_v1_sparse_blocks(
                    hf["atom_pairs"],
                    hf["chunk_boundaries"],
                    hf["chunk_shapes"],
                    hf["entries"],
                    orbital_counts,
                    spinful,
                    overlap=False,
                    path=str(d / "hamiltonian.npz"),
                )
            if orthogonal:
                S_R = {(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")}
            else:
                with np.load(d / "overlap.npz") as sf:
                    S_R = _assemble_v1_sparse_blocks(
                        sf["atom_pairs"],
                        sf["chunk_boundaries"],
                        sf["chunk_shapes"],
                        sf["entries"],
                        orbital_counts,
                        spinful,
                        overlap=True,
                        path=str(d / "overlap.npz"),
                    )
            R_pos = None
            if (d / "position_matrix.npz").is_file():
                with np.load(d / "position_matrix.npz") as pf:
                    ent = pf["entries"]
                    comps = (ent[:, 0], ent[:, 1], ent[:, 2]) if ent.shape[1] == 3 else (ent[0, :], ent[1, :], ent[2, :])
                    R_pos = tuple(
                        _assemble_v1_sparse_blocks(
                            pf["atom_pairs"],
                            pf["chunk_boundaries"],
                            pf["chunk_shapes"],
                            c,
                            orbital_counts,
                            spinful,
                            overlap=True,
                            path=str(d / "position_matrix.npz"),
                        )
                        for c in comps
                    )
        else:
            hfile = "hamiltonian_pred.h5" if (d / "hamiltonian_pred.h5").is_file() else "hamiltonian.h5"
            H_R = cls._read_v1_csr_file(d / hfile, orbital_counts, spinful, overlap=False)
            if orthogonal:
                S_R = {(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")}
            else:
                s_path = d / "overlap.h5"
                if not s_path.is_file():
                    raise AWError(ERR_INPUT_FORMAT, f"Missing overlap.h5 in non-orthogonal DeepH v1 dir {d}")
                S_R = cls._read_v1_csr_file(s_path, orbital_counts, spinful, overlap=True)
            pos_path = d / "position_matrix.h5"
            R_pos = cls._read_v1_position_file(pos_path, orbital_counts, spinful) if pos_path.is_file() else None

        shells = _parse_orbital_shells_from_lists(species_per_atom, ls_per_atom, counts, spinful)
        ef = info.get("fermi_energy_eV", info.get("fermi_level"))
        n_val = info.get("n_valence", info.get("occupation"))
        return TightBindingIR(
            n_ao=n_ao,
            counts=counts,
            lattice=lattice,
            rlat=rlat,
            orbital_positions=orb_pos,
            site_positions=site_positions,
            H_R=H_R,
            S_R=S_R,
            R_pos=R_pos,
            spinful=spinful,
            orthogonal_basis=orthogonal,
            fermi_energy_eV=float(ef) if ef is not None else None,
            n_valence=int(n_val) if n_val is not None else None,
            shells=shells,
            source_format="deeph_v1",
            source_dir=str(d),
            metadata={"info": info},
        )


def _hermitian_residual(blocks: dict[tuple[int, int, int], sp.csc_matrix]) -> tuple[float, bool]:
    max_diff = 0.0
    missing_pair = False
    for r, mat in blocks.items():
        nr = (-r[0], -r[1], -r[2])
        if nr not in blocks:
            val = float(np.max(np.abs(mat.data))) if mat.nnz > 0 else 0.0
            if val > 1e-10:
                missing_pair = True
            max_diff = max(max_diff, val)
            continue
        diff = mat - blocks[nr].getH()
        diff.eliminate_zeros()
        if diff.nnz > 0:
            max_diff = max(max_diff, float(np.max(np.abs(diff.data))))
    return max_diff, missing_pair


def detect_dimensionality(ir: TightBindingIR, *, tol: float = 1e-4) -> tuple[int, tuple[bool, bool, bool]]:
    periodic = [False, False, False]
    for r, mat in ir.H_R.items():
        if r == (0, 0, 0) or mat.nnz == 0:
            continue
        if float(np.max(np.abs(mat.data))) <= tol:
            continue
        for ax in range(3):
            if r[ax] != 0:
                periodic[ax] = True
    if 0 < ir.n_ao <= 512 and any(periodic):
        bases = (
            np.zeros(3, dtype=np.float64),
            np.array([0.13, 0.17, 0.11], dtype=np.float64),
        )
        probes = (0.17, 0.25, 0.37, 0.5)
        for ax in range(3):
            if not periodic[ax]:
                continue
            max_disp = 0.0
            for base in bases:
                kb = base.copy()
                kb[ax] = 0.0
                eb = la.eigvalsh(ir.bloch_H(kb), ir.bloch_S(kb))
                for kp in probes:
                    kh = kb.copy()
                    kh[ax] = kp
                    eh = la.eigvalsh(ir.bloch_H(kh), ir.bloch_S(kh))
                    max_disp = max(max_disp, float(np.max(np.abs(eh - eb))))
                    if max_disp > tol:
                        break
                if max_disp > tol:
                    break
            if max_disp <= tol:
                periodic[ax] = False
    axes = (periodic[0], periodic[1], periodic[2])
    return sum(periodic), axes


def _check_overlap_pd(S_R: dict[tuple[int, int, int], sp.csc_matrix], n_ao: int) -> tuple[bool, float, str]:
    s0 = sp.csc_matrix((n_ao, n_ao), dtype=np.complex128)
    for mat in S_R.values():
        s0 = s0 + mat
    s0 = 0.5 * (s0 + s0.getH())
    diag_min = float(np.min(np.real(s0.diagonal())))
    if diag_min <= 0.0:
        return False, diag_min, "diagonal"
    if n_ao <= 1024:
        ev_min = float(np.min(np.linalg.eigvalsh(s0.toarray())))
        return ev_min > 1e-10, ev_min, "dense_eigmin"
    try:
        import scipy.sparse.linalg as spla

        v0 = np.ones(n_ao, dtype=np.complex128) / np.sqrt(n_ao)
        ev_min = float(np.real(spla.eigsh(s0, k=1, which="SA", v0=v0, tol=1e-6, maxiter=2000, return_eigenvectors=False)[0]))
        return ev_min > 1e-10, ev_min, "sparse_eigsh_sa"
    except Exception:
        ev_min = float(np.min(np.linalg.eigvalsh(s0.toarray())))
        return ev_min > 1e-10, ev_min, "dense_eigmin_fallback"


def validate_ir(ir: TightBindingIR, *, hermitian_tol: float = 1e-4, check_pd: bool = True) -> dict[str, Any]:
    h_res, h_miss = _hermitian_residual(ir.H_R)
    if h_res > hermitian_tol:
        raise AWError(
            ERR_NON_HERMITIAN,
            f"Hamiltonian violates H(-R) == H(R)^H (max residual {h_res:.4g} eV, missing_pair={h_miss})",
        )
    s_res, s_miss = _hermitian_residual(ir.S_R)
    if s_res > hermitian_tol:
        raise AWError(
            ERR_NON_HERMITIAN,
            f"Overlap matrix violates S(-R) == S(R)^H (max residual {s_res:.4g}, missing_pair={s_miss})",
        )
    if check_pd:
        pd_ok, s_min, pd_method = _check_overlap_pd(ir.S_R, ir.n_ao)
        if not pd_ok:
            raise AWError(
                ERR_S_NOT_PD,
                f"Overlap matrix S(Gamma) is not positive definite (min={s_min:.4g}, method={pd_method})",
            )
    else:
        pd_ok, s_min, pd_method = True, float("nan"), "skipped"

    dim, periodic_axes = detect_dimensionality(ir)
    return {
        "status": "ok",
        "dimension": dim,
        "periodic_axes": list(periodic_axes),
        "H_hermitian_residual_eV": h_res,
        "S_hermitian_residual": s_res,
        "S_gamma_pd_ok": pd_ok,
        "S_gamma_min_metric": None if np.isnan(s_min) else s_min,
        "S_gamma_pd_method": pd_method,
    }


def spin_indices(counts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    up: list[int] = []
    dn: list[int] = []
    start = 0
    for c in counts:
        if c % 2 != 0:
            raise AWError(ERR_INPUT_INVALID, f"Spinful atom block has odd size {c}")
        h = c // 2
        up.extend(range(start, start + h))
        dn.extend(range(start + h, start + c))
        start += c
    return np.asarray(up, dtype=int), np.asarray(dn, dtype=int)


def _max_coupling(blocks: dict[tuple[int, int, int], sp.csc_matrix], up: np.ndarray, dn: np.ndarray) -> float:
    m = 0.0
    for v in blocks.values():
        a = v[up, :][:, dn]
        b = v[dn, :][:, up]
        if a.nnz > 0:
            m = max(m, float(np.max(np.abs(a.data))))
        if b.nnz > 0:
            m = max(m, float(np.max(np.abs(b.data))))
    return m


def trs_breaking_norm(ir: TightBindingIR) -> float:
    if not ir.spinful:
        return 0.0
    up, dn = spin_indices(ir.counts)
    m = 0.0
    for v in ir.H_R.values():
        huu = v[up, :][:, up]
        hdd = v[dn, :][:, dn]
        hud = v[up, :][:, dn]
        hdu = v[dn, :][:, up]
        d1 = huu - hdd.conj()
        d2 = hud + hdu.conj()
        if d1.nnz > 0:
            m = max(m, float(np.max(np.abs(d1.data))))
        if d2.nnz > 0:
            m = max(m, float(np.max(np.abs(d2.data))))
    return m


def detect_spin_mode(ir: TightBindingIR, *, tol: float = 1e-8, trs_tol: float = 1e-4) -> tuple[SpinMode, float, float]:
    if not ir.spinful:
        return SpinMode.SPINLESS, 0.0, 0.0
    up, dn = spin_indices(ir.counts)
    coupling = max(_max_coupling(ir.H_R, up, dn), _max_coupling(ir.S_R, up, dn))
    if coupling <= tol:
        return SpinMode.COLLINEAR, coupling, 0.0
    trs_err = trs_breaking_norm(ir)
    mode = SpinMode.NONCOLLINEAR_MAGNETIC if trs_err > trs_tol else SpinMode.NONCOLLINEAR
    return mode, coupling, trs_err


def channel_inputs(ir: TightBindingIR, channel: str) -> TightBindingIR:
    if channel not in ("up", "dn"):
        raise AWError(ERR_USAGE, f"spin_channel must be 'up' or 'dn', got {channel!r}")
    if not ir.spinful:
        raise AWError(ERR_USAGE, "Cannot extract spin channel from spinless input")
    up, dn = spin_indices(ir.counts)
    ids = up if channel == "up" else dn
    H_R = {r: v[ids, :][:, ids].tocsc() for r, v in ir.H_R.items()}
    S_R = {r: v[ids, :][:, ids].tocsc() for r, v in ir.S_R.items()}
    R_pos = None
    if ir.R_pos is not None:
        R_pos = tuple({r: v[ids, :][:, ids].tocsc() for r, v in comp.items()} for comp in ir.R_pos)
    spin_R = None
    if ir.spin_R is not None:
        spin_R = tuple({r: v[ids, :][:, ids].tocsc() for r, v in comp.items()} for comp in ir.spin_R)
    new_counts = [c // 2 for c in ir.counts]
    new_shells: list[OrbitalShell] = []
    # Recompute clean contiguous spinless shells per atom
    if ir.shells:
        pos = 0
        seen: set[tuple[int, int]] = set()
        for sh in ir.shells:
            if sh.spin is not None and sh.spin != channel:
                continue
            key = (sh.atom, sh.shell_in_atom)
            if key in seen:
                continue
            seen.add(key)
            dim = sh.dim
            new_shells.append(
                OrbitalShell(
                    atom=sh.atom,
                    species=sh.species,
                    l=sh.l,
                    shell_in_atom=sh.shell_in_atom,
                    start=pos,
                    stop=pos + dim,
                    spin=None,
                )
            )
            pos += dim
    return TightBindingIR(
        n_ao=len(ids),
        counts=new_counts,
        lattice=ir.lattice.copy(),
        rlat=ir.rlat.copy(),
        orbital_positions=ir.orbital_positions[:, ids].copy(),
        site_positions=ir.site_positions.copy(),
        H_R=H_R,
        S_R=S_R,
        R_pos=R_pos,
        spin_R=spin_R,
        spinful=False,
        orthogonal_basis=ir.orthogonal_basis,
        fermi_energy_eV=ir.fermi_energy_eV,
        n_valence=ir.n_valence,
        shells=new_shells,
        source_format=ir.source_format,
        source_dir=ir.source_dir,
        metadata=dict(ir.metadata),
    )


def resolve_dock_exe(env: Optional[dict[str, str]] = None) -> Optional[str]:
    env_map = os.environ if env is None else env
    env_dock = env_map.get("AW_DOCK", "").strip()
    if env_dock and os.path.isfile(env_dock):
        return env_dock
    found = shutil.which("dock")
    return found


def dock_convert_to_deeph(
    src: str | Path,
    dst: str | Path,
    fmt: str,
    *,
    export_r: bool = False,
    dock_exe: Optional[str] = None,
    runner: Optional[Callable[..., Any]] = None,
) -> Path:
    """Convert raw DFT or legacy DeepH-v0 directory into DeepH-pack (v1) via DeepH-dock subprocess."""
    exe = dock_exe or resolve_dock_exe()
    if not exe:
        raise AWError(
            ERR_DOCK_UNAVAILABLE,
            "DeepH-dock executable not found; install deeph-dock or set AW_DOCK",
        )
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    run_fn = runner or (lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True))

    f = fmt.strip().lower()
    if f in ("deeph-v0", "deeph"):
        if not (src_p / "hamiltonians.h5").is_file() and (src_p / "hamiltonians_pred.h5").is_file():
            with tempfile.TemporaryDirectory() as stage_dir:
                stage_p = Path(stage_dir)
                for item in src_p.iterdir():
                    os.symlink(item.resolve(), stage_p / item.name)
                os.symlink((src_p / "hamiltonians_pred.h5").resolve(), stage_p / "hamiltonians.h5")
                run_fn([exe, "convert", "deeph", "upgrade", "-t", "-1", "--force", str(stage_p), str(dst_p)])
        else:
            run_fn([exe, "convert", "deeph", "upgrade", "-t", "-1", "--force", str(src_p), str(dst_p)])
        return dst_p.resolve()
    if f in ("openmx", "abacus", "fhi-aims", "qe", "siesta", "vasp"):
        cmd = [exe, "convert", f, "to-deeph", str(src_p), str(dst_p)]
        if export_r:
            cmd.append("--export-r")
        run_fn(cmd)
        return dst_p.resolve()
    raise AWError(ERR_USAGE, f"Unsupported --from-dft format '{fmt}'")


def _lift_spatial_dense_to_spinful(mat: np.ndarray, orbital_counts: list[int]) -> np.ndarray:
    """Lift a spatial (n_spat, n_spat) matrix into DeepH atom-local [orb_up; orb_dn] spinor space."""
    n_spat = sum(orbital_counts)
    n_ao = 2 * n_spat
    out = np.zeros((n_ao, n_ao), dtype=np.complex128)
    s_starts = np.cumsum([0] + orbital_counts)
    f_starts = np.cumsum([0] + [2 * c for c in orbital_counts])
    for i, ci in enumerate(orbital_counts):
        for j, cj in enumerate(orbital_counts):
            blk = mat[s_starts[i] : s_starts[i + 1], s_starts[j] : s_starts[j + 1]]
            ri, rj = int(f_starts[i]), int(f_starts[j])
            out[ri : ri + ci, rj : rj + cj] = blk
            out[ri + ci : ri + 2 * ci, rj + cj : rj + 2 * cj] = blk
    return out


def load_exact_overlaps_h5(
    path: str | Path,
    *,
    counts: Optional[list[int]] = None,
    spinful: bool = False,
) -> dict[str, Any]:
    """Load exact PAO overlaps & position matrices from `tools/exact_overlaps.py` (dense or `--format csr`).

    Returns:
      {
        "format": "dense" | "csr",
        "b_vectors": (nb, 3) float64 [1/Angstrom],
        "I_R": list[dict[(rx,ry,rz), csc_matrix]] of length nb,
        "R_pos": tuple[dict[(rx,ry,rz), csc_matrix], ...] of length 3,
        "report": dict,
      }
    """
    p = Path(path)
    h5 = DeepHAdapter._require_h5py(p)
    with h5.File(p, "r") as f:
        keys = set(f.keys())
        report: dict[str, Any] = {}
        if "report_json" in keys:
            raw_rep = f["report_json"][()]
            if isinstance(raw_rep, bytes):
                raw_rep = raw_rep.decode("utf-8")
            report = json.loads(str(raw_rep))

        b_vecs = np.asarray(f["b"][:], dtype=np.float64).reshape(-1, 3)
        nb = len(b_vecs)

        if "atom_pairs" in keys and "chunk_boundaries" in keys and "chunk_shapes" in keys:
            pairs = np.asarray(f["atom_pairs"][:], dtype=np.int64)
            bounds = np.asarray(f["chunk_boundaries"][:], dtype=np.int64)
            shapes = np.asarray(f["chunk_shapes"][:], dtype=np.int64)
            i_re = np.asarray(f["I_entries_re"][:], dtype=np.float64)
            i_im = np.asarray(f["I_entries_im"][:], dtype=np.float64)
            x_ent = np.asarray(f["X_entries"][:], dtype=np.float64)

            if counts is not None:
                orb_counts = [c // 2 for c in counts] if spinful else list(counts)
            elif "counts" in report:
                orb_counts = [int(x) for x in report["counts"]]
            else:
                raise AWError(ERR_INPUT_FORMAT, f"CSR exact_overlaps {p} requires counts or report_json.counts")

            # Normalize atom_pairs to 0-based atom indices if stored 1-based
            if pairs.ndim == 2 and pairs.shape[1] == 5:
                n_at = len(orb_counts)
                if pairs.size > 0 and np.min(pairs[:, 3:]) >= 1 and np.max(pairs[:, 3:]) == n_at:
                    pairs = pairs.copy()
                    pairs[:, 3:] -= 1

            nnz_total = int(bounds[-1])
            if i_re.shape == (nb, nnz_total):
                i_cplx_rows = i_re + 1j * i_im
            elif i_re.shape == (nnz_total, nb):
                i_cplx_rows = (i_re + 1j * i_im).T
            else:
                raise AWError(ERR_INPUT_FORMAT, f"Unexpected I_entries shape {i_re.shape} for nb={nb}, nnz={nnz_total}")

            if x_ent.shape == (3, nnz_total):
                x_rows = x_ent
            elif x_ent.shape == (nnz_total, 3):
                x_rows = x_ent.T
            else:
                raise AWError(ERR_INPUT_FORMAT, f"Unexpected X_entries shape {x_ent.shape} for nnz={nnz_total}")

            I_R = [
                _assemble_v1_sparse_blocks(
                    pairs, bounds, shapes, i_cplx_rows[ib], orb_counts, spinful, overlap=True, path=str(p)
                )
                for ib in range(nb)
            ]
            R_pos = tuple(
                _assemble_v1_sparse_blocks(
                    pairs, bounds, shapes, x_rows[ax], orb_counts, spinful, overlap=True, path=str(p)
                )
                for ax in range(3)
            )
            return {
                "format": "csr",
                "b_vectors": b_vecs,
                "I_R": I_R,
                "R_pos": R_pos,
                "report": report,
            }

        if {"R", "I_re", "I_im", "X"}.issubset(keys):
            rs = [tuple(int(x) for x in r) for r in f["R"][:]]
            i_re = np.asarray(f["I_re"][:], dtype=np.float64)
            i_im = np.asarray(f["I_im"][:], dtype=np.float64)
            x_arr = np.asarray(f["X"][:], dtype=np.float64)
            orb_counts = None
            if spinful:
                if counts is not None:
                    orb_counts = [c // 2 for c in counts]
                elif "counts" in report:
                    orb_counts = [int(x) for x in report["counts"]]
                else:
                    raise AWError(ERR_INPUT_FORMAT, f"Spinful dense exact_overlaps {p} requires counts")

            def _to_csc(mat: np.ndarray) -> sp.csc_matrix:
                if spinful:
                    assert orb_counts is not None
                    mat = _lift_spatial_dense_to_spinful(mat, orb_counts)
                m = sp.csc_matrix(mat, dtype=np.complex128)
                m.eliminate_zeros()
                return m

            I_R = []
            for ib in range(nb):
                i_dict: dict[tuple[int, int, int], sp.csc_matrix] = {}
                for ir_idx, r in enumerate(rs):
                    i_dict[r] = _to_csc(i_re[ib, ir_idx] + 1j * i_im[ib, ir_idx])
                I_R.append(i_dict)

            R_pos = tuple(
                {r: _to_csc(x_arr[ax, ir_idx].astype(np.complex128)) for ir_idx, r in enumerate(rs)}
                for ax in range(3)
            )
            return {
                "format": "dense",
                "b_vectors": b_vecs,
                "I_R": I_R,
                "R_pos": R_pos,
                "report": report,
            }

        raise AWError(ERR_INPUT_FORMAT, f"Unrecognized exact_overlaps HDF5 schema in {p}: keys={sorted(keys)}")
