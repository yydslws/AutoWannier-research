"""Unit and CLI regression tests for tools/exact_overlaps.py."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import exact_overlaps as ex


def _lift_spatial_to_spinful(mat: np.ndarray, orb_counts: list[int]) -> np.ndarray:
    n_sp = sum(orb_counts)
    out = np.zeros((2 * n_sp, 2 * n_sp), dtype=np.complex128)
    offs = np.cumsum([0] + list(orb_counts))
    for i, ci in enumerate(orb_counts):
        for j, cj in enumerate(orb_counts):
            blk = mat[offs[i]:offs[i + 1], offs[j]:offs[j + 1]]
            r0, c0 = 2 * offs[i], 2 * offs[j]
            out[r0:r0 + ci, c0:c0 + cj] = blk
            out[r0 + ci:r0 + 2 * ci, c0 + cj:c0 + 2 * cj] = blk
    return out


def _assemble_v1_blocks(pairs, bounds, shapes, entries, orb_counts, spinful: bool):
    n_sp = sum(orb_counts)
    n_tot = 2 * n_sp if spinful else n_sp
    offs = np.cumsum([0] + list(orb_counts))
    by_r: dict[tuple[int, int, int], tuple[list[int], list[int], list[complex]]] = {}
    for k in range(len(pairs)):
        rx, ry, rz, ai, aj = [int(x) for x in pairs[k]]
        r = (rx, ry, rz)
        sr, sc = int(shapes[k, 0]), int(shapes[k, 1])
        blk = entries[int(bounds[k]):int(bounds[k + 1])].reshape(sr, sc)
        rows, cols, vals = by_r.setdefault(r, ([], [], []))
        ii, jj = np.nonzero(blk)
        if not len(ii):
            continue
        vv = blk[ii, jj]
        if spinful:
            r0, c0 = 2 * int(offs[ai]), 2 * int(offs[aj])
            ci, cj = int(orb_counts[ai]), int(orb_counts[aj])
            rows.extend((r0 + ii).tolist()); cols.extend((c0 + jj).tolist()); vals.extend(vv.tolist())
            rows.extend((r0 + ci + ii).tolist()); cols.extend((c0 + cj + jj).tolist()); vals.extend(vv.tolist())
        else:
            r0, c0 = int(offs[ai]), int(offs[aj])
            rows.extend((r0 + ii).tolist()); cols.extend((c0 + jj).tolist()); vals.extend(vv.tolist())
    return {r: sp.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot), dtype=np.complex128) for r, (rows, cols, vals) in by_r.items()}


def load_exact_overlaps_h5(path, *, counts=None, spinful: bool = False):
    with h5py.File(path, "r") as f:
        keys = set(f.keys())
        report = {}
        if "report_json" in keys:
            raw = f["report_json"][()]
            report = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
        b_vecs = np.asarray(f["b"][:], dtype=np.float64).reshape(-1, 3)
        nb = len(b_vecs)
        if {"atom_pairs", "chunk_boundaries", "chunk_shapes"}.issubset(keys):
            pairs = np.asarray(f["atom_pairs"][:], dtype=np.int64)
            bounds = np.asarray(f["chunk_boundaries"][:], dtype=np.int64)
            shapes = np.asarray(f["chunk_shapes"][:], dtype=np.int64)
            i_re = np.asarray(f["I_entries_re"][:], dtype=np.float64)
            i_im = np.asarray(f["I_entries_im"][:], dtype=np.float64)
            x_ent = np.asarray(f["X_entries"][:], dtype=np.float64)
            orb_counts = [c // 2 for c in counts] if (counts is not None and spinful) else (list(counts) if counts is not None else [int(x) for x in report["counts"]])
            if pairs.size > 0 and np.min(pairs[:, 3:]) >= 1 and np.max(pairs[:, 3:]) == len(orb_counts):
                pairs = pairs.copy(); pairs[:, 3:] -= 1
            nnz = int(bounds[-1])
            i_rows = (i_re + 1j * i_im) if i_re.shape == (nb, nnz) else (i_re + 1j * i_im).T
            x_rows = x_ent if x_ent.shape == (3, nnz) else x_ent.T
            return {
                "format": "csr", "b_vectors": b_vecs, "report": report,
                "I_R": [_assemble_v1_blocks(pairs, bounds, shapes, i_rows[ib], orb_counts, spinful) for ib in range(nb)],
                "R_pos": tuple(_assemble_v1_blocks(pairs, bounds, shapes, x_rows[ax], orb_counts, spinful) for ax in range(3)),
            }
        rs = [tuple(int(x) for x in r) for r in f["R"][:]]
        i_re = np.asarray(f["I_re"][:], dtype=np.float64)
        i_im = np.asarray(f["I_im"][:], dtype=np.float64)
        x_arr = np.asarray(f["X"][:], dtype=np.float64)
        orb_counts = ([c // 2 for c in counts] if counts is not None else [int(x) for x in report["counts"]]) if spinful else None
        to_csc = lambda m: sp.csc_matrix(_lift_spatial_to_spinful(m, orb_counts) if spinful else m, dtype=np.complex128)
        return {
            "format": "dense", "b_vectors": b_vecs, "report": report,
            "I_R": [{r: to_csc(i_re[ib, ir] + 1j * i_im[ib, ir]) for ir, r in enumerate(rs)} for ib in range(nb)],
            "R_pos": tuple({r: to_csc(x_arr[ax, ir].astype(np.complex128)) for ir, r in enumerate(rs)} for ax in range(3)),
        }


def _write_gaussian_pao(path: Path, alpha_s: float = 0.8, alpha_p: float = 0.7, r_max_bohr: float = 5.0) -> None:
    """Write a synthetic OpenMX .pao file with L=0 and L=1 Gaussian radial orbitals."""
    r = np.geomspace(1e-4, r_max_bohr, 400)
    x_ln = np.log(r)
    # R_0(r) = sqrt(4*pi) * (2*alpha/pi)^(3/4) * exp(-alpha*r^2)
    c0 = np.sqrt(4.0 * np.pi) * (2.0 * alpha_s / np.pi) ** 0.75
    rad0 = c0 * np.exp(-alpha_s * r * r)
    # Normalized p radial: integral_0^inf r^2 R_1(r)^2 dr = 1 -> R_1(r) = sqrt(16*alpha^2 / 3) * (2*alpha/pi)^(3/4) * r * exp(-alpha*r^2) * ...
    # Actually int_0^inf r^4 exp(-2*a*r^2) dr = 3*sqrt(pi) / (8 * (2*a)^(5/2)), and Y_1 is normalized over sphere so int R_1^2 r^2 dr = 1
    norm_p = np.sqrt((8.0 * (2.0 * alpha_p) ** 2.5) / (3.0 * np.sqrt(np.pi)))
    rad1 = norm_p * r * np.exp(-alpha_p * r * r)

    lines = [
        "# synthetic Gaussian PAO",
        f"radial.cutoff.radius  {r_max_bohr:.6f}",
        "<pseudo.atomic.orbitals.L=0",
    ]
    for xi, ri, v0 in zip(x_ln, r, rad0):
        lines.append(f" {xi:.12e} {ri:.12e} {v0:.12e}")
    lines.append("pseudo.atomic.orbitals.L=0>")
    lines.append("<pseudo.atomic.orbitals.L=1")
    for xi, ri, v1 in zip(x_ln, r, rad1):
        lines.append(f" {xi:.12e} {ri:.12e} {v1:.12e}")
    lines.append("pseudo.atomic.orbitals.L=1>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _analytic_s_overlap(d_bohr: np.ndarray, alpha: float = 0.8) -> float:
    return float(np.exp(-0.5 * alpha * float(np.dot(d_bohr, d_bohr))))


def _build_synthetic_v0_and_v1(base: Path, *, alpha_s: float = 0.8) -> tuple[Path, Path, Path, Path, np.ndarray]:
    """Create matching synthetic DeepH v0 (s-only, analytic) and DeepH v1 (s+p) dirs + PAO + openmx.dat."""
    pao_dir = base / "pao_store"
    pao_dir.mkdir(parents=True, exist_ok=True)
    pao_file = pao_dir / "H5.0.pao"
    _write_gaussian_pao(pao_file, alpha_s=alpha_s, r_max_bohr=5.0)

    omx_dat = base / "openmx.dat"
    omx_dat.write_text(
        "DATA.PATH /nonexistent/dft_data_path\n"
        "<Definition.of.Atomic.Species\n"
        " H H5.0-s1p1 H_PBE\n"
        "Definition.of.Atomic.Species>\n",
        encoding="utf-8",
    )

    # 2 atoms along x in a cell with a1 = 4.0 A, a2 = 10.0 A, a3 = 10.0 A
    lat_cols = np.diag([4.0, 10.0, 10.0])
    pos_ang = np.array([[0.0, 0.0, 0.0], [1.4, 0.2, 0.0]], dtype=float)  # (n_atoms, 3)

    # Analytical b=0 overlaps for s-only DeepH v0
    v0_dir = base / "deeph_v0"
    v0_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(v0_dir / "lat.dat", lat_cols)
    # Write site_positions as (3, n_atoms) canonical DeepH v0
    np.savetxt(v0_dir / "site_positions.dat", pos_ang.T)
    (v0_dir / "element.dat").write_text("H\nH\n", encoding="utf-8")
    (v0_dir / "orbital_types.dat").write_text("0\n0\n", encoding="utf-8")

    r_list = [(0, 0, 0), (1, 0, 0), (-1, 0, 0)]
    with h5py.File(v0_dir / "overlaps.h5", "w") as f:
        for rx, ry, rz in r_list:
            r_vec = np.array([rx, ry, rz], dtype=float)
            for i in range(2):
                for j in range(2):
                    d_bohr = (pos_ang[j] + lat_cols @ r_vec - pos_ang[i]) / ex.BOHR
                    val = _analytic_s_overlap(d_bohr, alpha=alpha_s)
                    f.create_dataset(f"[{rx},{ry},{rz},{i+1},{j+1}]", data=np.array([[val]], dtype=np.float64))

    # Build DeepH v1 directory with s+p orbitals (4 orbitals/atom) using wiki ordering
    v1_dir = base / "deeph_v1"
    v1_dir.mkdir(parents=True, exist_ok=True)
    poscar = "\n".join([
        "H2 synthetic v1",
        "1.0",
        " 4.0 0.0 0.0",
        " 0.0 10.0 0.0",
        " 0.0 0.0 10.0",
        "H",
        "2",
        "Cartesian",
        f" {pos_ang[0,0]} {pos_ang[0,1]} {pos_ang[0,2]}",
        f" {pos_ang[1,0]} {pos_ang[1,1]} {pos_ang[1,2]}",
    ])
    (v1_dir / "POSCAR").write_text(poscar + "\n", encoding="utf-8")
    (v1_dir / "info.json").write_text(
        json.dumps({"elements_orbital_map": {"H": [0, 1]}, "spinful": False}),
        encoding="utf-8",
    )

    # Compute exact b=0 blocks via ex.block and permute to wiki order for overlap.h5
    rad = ex.load_pao(pao_file, (1, 1))
    ex.init_worker(
        dict(
            pos=pos_ang / ex.BOHR,
            lat=lat_cols / ex.BOHR,
            bs=np.zeros((0, 3), dtype=float),
            rad=[rad, rad],
            cut=[rad[0][1][-1], rad[0][1][-1]],
            counts=[4, 4],
            species_sig=["H:0,1", "H:0,1"],
            quality=(100, 60, 32),
        )
    )
    perm_atom = np.array([0, 2, 3, 1], dtype=int)  # s=0, p(openmx_to_wiki=[1,2,0])+1 = [2,3,1]
    pairs, bounds, shapes, entries = [], [0], [], []
    for rx, ry, rz in r_list:
        for i in range(2):
            for j in range(2):
                _, blk_res = ex.block((rx, ry, rz, i + 1, j + 1))
                blk = blk_res[0].real[np.ix_(perm_atom, perm_atom)]
                pairs.append([rx, ry, rz, i, j])
                shapes.append([4, 4])
                entries.append(blk.ravel())
                bounds.append(bounds[-1] + 16)
    with h5py.File(v1_dir / "overlap.h5", "w") as f:
        f.create_dataset("atom_pairs", data=np.asarray(pairs, dtype=np.int64))
        f.create_dataset("chunk_boundaries", data=np.asarray(bounds, dtype=np.int64))
        f.create_dataset("chunk_shapes", data=np.asarray(shapes, dtype=np.int64))
        f.create_dataset("entries", data=np.concatenate(entries))

    bvecs = np.array([[0.25, 0.0, 0.0], [0.0, 0.15, -0.1]], dtype=float)
    bvecs_path = base / "bvecs.json"
    bvecs_path.write_text(json.dumps(bvecs.tolist()), encoding="utf-8")
    return v0_dir, v1_dir, omx_dat, pao_dir, bvecs_path


class ExactOverlapHelpers(unittest.TestCase):
    def test_openmx_to_wiki_matches_deeph_dock(self):
        self.assertEqual(list(ex.openmx_to_wiki(0)), [0])
        self.assertEqual(list(ex.openmx_to_wiki(1)), [1, 2, 0])
        self.assertEqual(list(ex.openmx_to_wiki(2)), [2, 4, 0, 3, 1])
        self.assertEqual(list(ex.openmx_to_wiki(3)), [6, 4, 2, 0, 1, 3, 5])

    def test_species_pao_parses_definition_block(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "openmx.dat"
            p.write_text("DATA.PATH /opt/DFT_DATA19\n<Definition.of.Atomic.Species\n Sc Sc9.0-s3p2d1 Sc_PBE19\n"
                         " Cu Cu6.0H-s3p2d1 Cu_PBE19H\nDefinition.of.Atomic.Species>\n")
            t = ex.species_pao(p)
            self.assertEqual(t["Sc"], Path("/opt/DFT_DATA19/PAO/Sc9.0.pao"))
            self.assertEqual(t["Cu"], Path("/opt/DFT_DATA19/PAO/Cu6.0H.pao"))

    def test_real_harmonics_are_orthonormal(self):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(200000, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        for l in range(4):
            Y = ex.angular(l, *v.T)
            gram = 4 * np.pi * (Y.T @ Y) / len(v)
            self.assertLess(np.abs(gram - np.eye(2 * l + 1)).max(), 0.03, f"l={l}")

    def test_g_shell_l4_orthonormal_and_l_gt_4_rejected(self):
        rng = np.random.default_rng(1)
        v = rng.normal(size=(250000, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        Y4 = ex.angular(4, *v.T)
        self.assertEqual(Y4.shape, (len(v), 9))
        gram4 = 4 * np.pi * (Y4.T @ Y4) / len(v)
        self.assertLess(np.abs(gram4 - np.eye(9)).max(), 0.04)

        with self.assertRaises(ValueError):
            ex.angular(5, *v[:10].T)

    def test_pao_dir_and_aw_pao_dir_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pao_dir = base / "custom_pao"
            pao_dir.mkdir()
            pao_path = pao_dir / "Mo7.0.pao"
            _write_gaussian_pao(pao_path)
            omx = base / "openmx.dat"
            omx.write_text(
                "DATA.PATH /definitely/missing/dft_data\n"
                "<Definition.of.Atomic.Species\n"
                " Mo Mo7.0-s2p2d1 Mo_PBE19\n"
                "Definition.of.Atomic.Species>\n",
                encoding="utf-8",
            )
            # 1) --pao-dir explicit parameter
            tab_cli = ex.species_pao(omx, pao_dir=str(pao_dir))
            self.assertEqual(tab_cli["Mo"], pao_path)

            # 2) AW_PAO_DIR environment fallback
            old_env = os.environ.get("AW_PAO_DIR")
            try:
                os.environ["AW_PAO_DIR"] = str(pao_dir)
                tab_env = ex.species_pao(omx)
                self.assertEqual(tab_env["Mo"], pao_path)
            finally:
                if old_env is None:
                    os.environ.pop("AW_PAO_DIR", None)
                else:
                    os.environ["AW_PAO_DIR"] = old_env

    def test_site_positions_shape_normalization_n_not_3_and_n_eq_3(self):
        # n_atoms = 2 (!= 3): both (3, 2) and (2, 3) normalize to (2, 3)
        pos_2x3 = np.array([[0.0, 0.0, 0.0], [1.5, 0.5, 0.2]])
        self.assertTrue(np.allclose(ex.normalize_site_positions(pos_2x3.T, 2), pos_2x3))
        self.assertTrue(np.allclose(ex.normalize_site_positions(pos_2x3, 2), pos_2x3))

        # n_atoms = 3: disambiguate (n_atoms, 3) vs (3, n_atoms) using refs + lat
        lat = np.diag([10.0, 10.0, 10.0])
        pos_3x3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [8.5, 4.0, 3.0]])
        # Strong overlap between atom 1 and 2 at R=(0,0,0), weak/distant between 1 and 3
        refs = {
            (0, 0, 0, 1, 2): np.array([[0.8]]),
            (0, 0, 0, 1, 3): np.array([[0.0]]),
            (0, 0, 0, 2, 3): np.array([[0.0]]),
        }
        # When stored as (3, n_atoms) = pos_3x3.T, dist(1,2)=1.0 vs row-wise dist(1,2)=sqrt(1 + 4^2)=4.12
        norm_col = ex.normalize_site_positions(pos_3x3.T, 3, lat=lat, refs=refs)
        self.assertTrue(np.allclose(norm_col, pos_3x3))
        # When stored as (n_atoms, 3) = pos_3x3, row-wise dist(1,2)=1.0 < col-wise dist(1,2)=8.56
        norm_row = ex.normalize_site_positions(pos_3x3, 3, lat=lat, refs=refs)
        self.assertTrue(np.allclose(norm_row, pos_3x3))

    def test_dist_exceeding_cutoff_sum_early_exit_zero_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            pao = Path(tmp) / "H.pao"
            _write_gaussian_pao(pao, r_max_bohr=3.0)
            rad = ex.load_pao(pao, (1,))
            ex.init_worker(
                dict(
                    pos=np.array([[0.0, 0.0, 0.0], [6.5, 0.0, 0.0]]),  # dist=6.5 >= 3.0+3.0=6.0 Bohr
                    lat=np.diag([20.0, 20.0, 20.0]),
                    bs=np.array([[0.1, 0.2, 0.0]]),
                    rad=[rad, rad],
                    cut=[3.0, 3.0],
                    counts=[1, 1],
                    species_sig=["H:0", "H:0"],
                    quality=(60, 40, 16),
                )
            )
            key, out = ex.block((0, 0, 0, 1, 2))
            self.assertEqual(key, (0, 0, 0, 1, 2))
            self.assertEqual(out.shape, (5, 1, 1))
            self.assertTrue(np.all(out == 0.0))

    def test_csr_vs_dense_equivalence_and_cache_and_deeph_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            v0_dir, v1_dir, omx_dat, pao_dir, bvecs_path = _build_synthetic_v0_and_v1(base)
            bvecs = np.array(json.loads(bvecs_path.read_text()), dtype=float)
            script = str(ROOT / "tools" / "exact_overlaps.py")
            cache_dir = base / "cache"

            # 1) DeepH v0: dense (with cache miss then hit) vs csr (--no-cache, --workers 1)
            v0_dense = base / "v0_dense.h5"
            v0_csr = base / "v0_csr.h5"

            p1 = subprocess.run(
                [
                    sys.executable, script, str(v0_dir), str(omx_dat), str(bvecs_path), str(v0_dense),
                    "--format", "dense", "--pao-dir", str(pao_dir), "--cache-dir", str(cache_dir),
                    "--workers", "1", "--quality", "80", "48", "24",
                ],
                capture_output=True, text=True, check=True,
            )
            rep1 = json.loads(p1.stdout.strip().splitlines()[-1])
            self.assertTrue(rep1["b0_passed"])
            self.assertFalse(rep1.get("cache_hit", False))

            # Second identical run should hit disk cache
            v0_dense_cached = base / "v0_dense_cached.h5"
            p2 = subprocess.run(
                [
                    sys.executable, script, str(v0_dir), str(omx_dat), str(bvecs_path), str(v0_dense_cached),
                    "--format", "dense", "--pao-dir", str(pao_dir), "--cache-dir", str(cache_dir),
                    "--workers", "1", "--quality", "80", "48", "24",
                ],
                capture_output=True, text=True, check=True,
            )
            rep2 = json.loads(p2.stdout.strip().splitlines()[-1])
            self.assertTrue(rep2.get("cache_hit", False))

            # --no-cache must bypass cache_hit
            v0_nocache = base / "v0_nocache.h5"
            p3 = subprocess.run(
                [
                    sys.executable, script, str(v0_dir), str(omx_dat), str(bvecs_path), str(v0_nocache),
                    "--format", "dense", "--pao-dir", str(pao_dir), "--cache-dir", str(cache_dir),
                    "--no-cache", "--workers", "1", "--quality", "80", "48", "24",
                ],
                capture_output=True, text=True, check=True,
            )
            rep3 = json.loads(p3.stdout.strip().splitlines()[-1])
            self.assertFalse(rep3.get("cache_hit", False))

            # Run CSR mode on v0
            subprocess.run(
                [
                    sys.executable, script, str(v0_dir), str(omx_dat), str(bvecs_path), str(v0_csr),
                    "--format", "csr", "--pao-dir", str(pao_dir), "--workers", "1", "--quality", "80", "48", "24",
                ],
                capture_output=True, text=True, check=True,
            )

            # Verify dense vs CSR loaded via load_exact_overlaps_h5 are numerically identical
            d_loaded = load_exact_overlaps_h5(v0_dense)
            c_loaded = load_exact_overlaps_h5(v0_csr)
            self.assertEqual(d_loaded["format"], "dense")
            self.assertEqual(c_loaded["format"], "csr")
            self.assertTrue(np.allclose(d_loaded["b_vectors"], bvecs))
            self.assertTrue(np.allclose(c_loaded["b_vectors"], bvecs))
            for ib in range(len(bvecs)):
                for r in d_loaded["I_R"][ib]:
                    self.assertTrue(
                        np.allclose(d_loaded["I_R"][ib][r].toarray(), c_loaded["I_R"][ib][r].toarray(), atol=1e-12)
                    )
            for ax in range(3):
                for r in d_loaded["R_pos"][ax]:
                    self.assertTrue(
                        np.allclose(d_loaded["R_pos"][ax][r].toarray(), c_loaded["R_pos"][ax][r].toarray(), atol=1e-12)
                    )

            # Verify analytical Gaussian I(b) and X values for v0 s-orbitals
            lat_cols = np.diag([4.0, 10.0, 10.0])
            pos_ang = np.array([[0.0, 0.0, 0.0], [1.4, 0.2, 0.0]], dtype=float)
            for ib, b_ang in enumerate(bvecs):
                b_bohr = b_ang * ex.BOHR
                for r in d_loaded["I_R"][ib]:
                    got_I = d_loaded["I_R"][ib][r].toarray()
                    for i in range(2):
                        for j in range(2):
                            d_ang = pos_ang[j] + lat_cols @ np.array(r, dtype=float) - pos_ang[i]
                            c_ang = pos_ang[i] + 0.5 * d_ang
                            s0 = _analytic_s_overlap(d_ang / ex.BOHR, alpha=0.8)
                            ref_I = s0 * np.exp(-float(np.dot(b_bohr, b_bohr)) / (8.0 * 0.8)) * np.exp(-1j * float(np.dot(b_ang, c_ang)))
                            self.assertAlmostEqual(got_I[i, j], ref_I, delta=2e-4)
                            for ax in range(3):
                                got_X = d_loaded["R_pos"][ax][r].toarray()[i, j].real
                                self.assertAlmostEqual(got_X, c_ang[ax] * s0, delta=2e-4)

            # 2) DeepH v1 (s+p with wiki permutation): dense vs csr equivalence + spinful lift parity
            v1_dense = base / "v1_dense.h5"
            v1_csr = base / "v1_csr.h5"
            subprocess.run(
                [
                    sys.executable, script, str(v1_dir), str(omx_dat), str(bvecs_path), str(v1_dense),
                    "--format", "dense", "--pao-dir", str(pao_dir), "--workers", "1", "--quality", "80", "48", "24",
                ],
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                [
                    sys.executable, script, str(v1_dir), str(omx_dat), str(bvecs_path), str(v1_csr),
                    "--format", "csr", "--pao-dir", str(pao_dir), "--workers", "1", "--quality", "80", "48", "24",
                ],
                capture_output=True, text=True, check=True,
            )
            v1_d = load_exact_overlaps_h5(v1_dense, counts=[8, 8], spinful=True)
            v1_c = load_exact_overlaps_h5(v1_csr, counts=[8, 8], spinful=True)
            for ib in range(len(bvecs)):
                for r in v1_d["I_R"][ib]:
                    m_d = v1_d["I_R"][ib][r].toarray()
                    m_c = v1_c["I_R"][ib][r].toarray()
                    self.assertEqual(m_d.shape, (16, 16))
                    self.assertTrue(np.allclose(m_d, m_c, atol=1e-12))
            for ax in range(3):
                for r in v1_d["R_pos"][ax]:
                    self.assertTrue(
                        np.allclose(v1_d["R_pos"][ax][r].toarray(), v1_c["R_pos"][ax][r].toarray(), atol=1e-12)
                    )


if __name__ == "__main__":
    unittest.main()
