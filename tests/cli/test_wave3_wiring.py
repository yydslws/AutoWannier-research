"""End-to-end & contract tests for Wave 3 unified production CLI wiring:
  - A4 Automatic physical-goal mode routing (--mode auto|wannier|primitive-unfold|defect-extract)
  - A1 Incremental Wannierization (--incremental-from, --gauge-anchor-gamma, --warm-solve)
  - Rank 8 Mixed-precision sparse solver (--solver-precision fp64|fp32-ir|fp32-ir-gmres|auto-ram-relief)
  - N3 Adaptive k-Audit (--adaptive-k-audit)
  - N4 Distributed solve cache entry (--distributed-nodes, --distributed-ranks-per-node)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fewband_fixture

JULIA = os.environ.get("AW_JULIA") or shutil.which("julia")
AUTOWANNIER = ROOT / "autowannier"


def _write_2x2_supercell(path: Path, *, break_symmetry: bool = False):
    """Build an exact 2x2x1 periodic supercell (4 primitive cells, 1 atom/pc, 4 AO/atom = 16 AO)
    in DeepH-pack format, with optional symmetry-breaking onsite defect on atom 0."""
    path.mkdir(parents=True, exist_ok=True)
    # Primitive 1-atom 4-orbital TB (2 valence below Ef, 2 conduction above Ef)
    a_pc = 3.0
    c_vac = 20.0
    n_orb = 4
    h_onsite = np.diag([-3.5, -2.2, 2.0, 3.2]).astype(np.complex128)
    h_hop = np.array([
        [0.25, 0.08, 0.02, 0.00],
        [0.08, 0.20, 0.00, 0.02],
        [0.02, 0.00, -0.22, 0.06],
        [0.00, 0.02, 0.06, -0.18],
    ], dtype=np.complex128)
    s_hop = 0.03 * np.eye(n_orb, dtype=np.complex128)

    # 2x2x1 supercell atom grid: (0,0), (1,0), (0,1), (1,1)
    cell_coords = [(0, 0), (1, 0), (0, 1), (1, 1)]
    nat = len(cell_coords)
    n_ao = nat * n_orb
    coord_to_idx = {xy: i for i, xy in enumerate(cell_coords)}

    H_blocks = {}
    S_blocks = {}

    def add_blk(store, R, i, j, mat):
        key = (R[0], R[1], R[2], i, j)
        if key not in store:
            store[key] = np.zeros((n_orb, n_orb), dtype=np.complex128)
        store[key] += mat

    for i, (ix, iy) in enumerate(cell_coords):
        h0 = h_onsite.copy()
        if break_symmetry and i == 0:
            # Strong onsite defect perturbation breaking translational invariance!
            h0 += np.diag([1.8, 2.5, -1.5, -1.2])
        add_blk(H_blocks, (0, 0, 0), i, i, h0)
        add_blk(S_blocks, (0, 0, 0), i, i, np.eye(n_orb, dtype=np.complex128))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = ix + dx, iy + dy
            Rx, jx = divmod(nx, 2)
            Ry, jy = divmod(ny, 2)
            j = coord_to_idx[(jx, jy)]
            add_blk(H_blocks, (Rx, Ry, 0), i, j, h_hop)
            add_blk(S_blocks, (Rx, Ry, 0), i, j, s_hop)

    def dump_h5(fname: Path, store: dict):
        keys = sorted(store.keys())
        atom_pairs = np.asarray(keys, dtype=np.int64)
        chunk_shapes = np.asarray([[n_orb, n_orb] for _ in keys], dtype=np.int64)
        entries = [store[k].ravel(order="C") for k in keys]
        bounds = [0]
        for e in entries:
            bounds.append(bounds[-1] + e.size)
        with h5py.File(fname, "w") as f:
            f.create_dataset("atom_pairs", data=atom_pairs)
            f.create_dataset("chunk_shapes", data=chunk_shapes)
            f.create_dataset("chunk_boundaries", data=np.asarray(bounds, dtype=np.int64))
            f.create_dataset("entries", data=np.concatenate(entries))

    dump_h5(path / "hamiltonian.h5", H_blocks)
    dump_h5(path / "overlap.h5", S_blocks)

    pos_lines = [f"  {ix * a_pc:.8f}  {iy * a_pc:.8f}  10.00000000" for (ix, iy) in cell_coords]
    poscar = "\n".join([
        "Synthetic 2x2x1 Supercell",
        "1.0",
        f"  {2 * a_pc:.8f}  0.00000000  0.00000000",
        f"  0.00000000  {2 * a_pc:.8f}  0.00000000",
        f"  0.00000000  0.00000000  {c_vac:.8f}",
        "C",
        str(nat),
        "Cartesian",
        *pos_lines,
        "",
    ])
    (path / "POSCAR").write_text(poscar, encoding="utf-8")
    info = {
        "atoms_quantity": nat,
        "orbits_quantity": n_ao,
        "orthogonal_basis": False,
        "spinful": False,
        "fermi_energy_eV": 0.0,
        "n_valence": 2 * nat * 2,
        "elements_orbital_map": {"C": [0, 1]},
    }
    (path / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def _perturb_deeph_dir(src: Path, dst: Path, scale: float = 0.015):
    """Copy a synthetic DeepH-pack directory and apply a small smooth Hermitian perturbation to H(R)."""
    shutil.copytree(src, dst)
    with h5py.File(dst / "hamiltonian.h5", "r+") as f:
        pairs = f["atom_pairs"][:]
        shapes = f["chunk_shapes"][:]
        bounds = f["chunk_boundaries"][:]
        entries = f["entries"][:].copy()
        for idx, (rx, ry, rz, i, j) in enumerate(pairs):
            if (rx, ry, rz) == (0, 0, 0) and i == j:
                p0, p1 = int(bounds[idx]), int(bounds[idx + 1])
                nr, nc = int(shapes[idx, 0]), int(shapes[idx, 1])
                blk = entries[p0:p1].reshape(nr, nc)
                blk += scale * np.diag(np.linspace(-1.0, 1.0, nr))
                entries[p0:p1] = blk.ravel(order="C")
        f["entries"][:] = entries
    return dst


def _run_cli(args, env_extra=None):
    env = os.environ.copy()
    if JULIA:
        env["AW_JULIA"] = JULIA
    env["AW_PYTHON"] = sys.executable
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [str(AUTOWANNIER), *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


class TestWave3StaticContract(unittest.TestCase):
    def test_usage_and_flags_documented(self):
        sh = AUTOWANNIER.read_text()
        for flag in (
            "--mode",
            "--incremental-from",
            "--gauge-anchor-gamma",
            "--warm-solve",
            "--solver-precision",
            "--adaptive-k-audit",
            "--distributed-nodes",
            "--distributed-ranks-per-node",
        ):
            self.assertIn(flag, sh, f"Missing {flag} in autowannier CLI usage")

    def test_invalid_flags_return_exit_usage(self):
        if not JULIA:
            self.skipTest("Julia not available")
        with tempfile.TemporaryDirectory() as td:
            inp = fewband_fixture.write(Path(td) / "in")
            r1 = _run_cli([str(inp), "-o", str(Path(td) / "o1"), "--mode", "bogus"])
            self.assertEqual(r1.returncode, 2, r1.stderr)
            r2 = _run_cli([str(inp), "-o", str(Path(td) / "o2"), "--solver-precision", "fp16"])
            self.assertEqual(r2.returncode, 2, r2.stderr)
            r3 = _run_cli([str(inp), "-o", str(Path(td) / "o3"), "--gauge-anchor-gamma", "-1.0"])
            self.assertEqual(r3.returncode, 2, r3.stderr)


@unittest.skipUnless(JULIA, "Julia not available")
class TestWave3EndToEndWiring(unittest.TestCase):
    def test_a4_primitive_unfold_and_auto_routing(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pristine = _write_2x2_supercell(tdp / "sc_pristine", break_symmetry=False)
            broken = _write_2x2_supercell(tdp / "sc_broken", break_symmetry=True)

            # 1. Explicit --mode primitive-unfold on pristine supercell -> PASS
            out_pu = tdp / "out_pu"
            r = _run_cli([str(pristine), "-o", str(out_pu), "--mode", "primitive-unfold"])
            self.assertEqual(r.returncode, 0, f"stdout={r.stdout}\nstderr={r.stderr}")
            rep = json.loads((out_pu / "report.json").read_text())
            self.assertEqual(rep["execution_mode"], "primitive-unfold")
            self.assertEqual(rep["mode_routing"]["selected_mode"], "primitive-unfold")
            self.assertAlmostEqual(rep["primitive_unfold"]["compression_ratio"], 4.0)
            self.assertLess(rep["primitive_unfold"]["parity_rms_meV"], 1e-4)
            self.assertTrue((out_pu / "primitive_bands.csv").is_file())
            self.assertTrue((out_pu / "primitive_symmetry.json").is_file())

            # 2. Explicit --mode primitive-unfold on symmetry-broken cell -> STRICTLY REFUSED!
            out_bad = tdp / "out_bad"
            r_bad = _run_cli([str(broken), "-o", str(out_bad), "--mode", "primitive-unfold"])
            self.assertEqual(r_bad.returncode, 1, f"Expected refusal rc=1, got {r_bad.returncode}")
            rep_bad = json.loads((out_bad / "report.json").read_text())
            self.assertEqual(rep_bad["error_code"], "ERR_SYMMETRY_BROKEN")

            # 3. --mode auto on pristine supercell with NO explicit target -> routes to primitive-unfold
            out_auto = tdp / "out_auto"
            r_auto = _run_cli([str(pristine), "-o", str(out_auto), "--mode", "auto"])
            self.assertEqual(r_auto.returncode, 0, f"stdout={r_auto.stdout}\nstderr={r_auto.stderr}")
            rep_auto = json.loads((out_auto / "report.json").read_text())
            self.assertEqual(rep_auto["mode_routing"]["requested_mode"], "auto")
            self.assertEqual(rep_auto["mode_routing"]["selected_mode"], "primitive-unfold")

            # 4. --mode auto with EXPLICIT user target -> NEVER overrides user target, stays in wannier
            out_keep = tdp / "out_keep"
            r_keep = _run_cli([
                str(pristine), "-o", str(out_keep), "--mode", "auto",
                "--target", "count:8", "--kmesh", "4,4,1", "--tolerance-meV", "50",
            ])
            self.assertEqual(r_keep.returncode, 0, f"stdout={r_keep.stdout}\nstderr={r_keep.stderr}")
            rep_keep = json.loads((out_keep / "report.json").read_text())
            self.assertEqual(rep_keep["mode_routing"]["selected_mode"], "wannier")
            self.assertEqual(rep_keep["mode_routing"]["reason"], "explicit_user_target_preserved_in_wannier_mode")

    def test_a1_incremental_wannier_and_n3_adaptive_k_audit(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ref_in = fewband_fixture.write(tdp / "ref_in", seed=20261214)
            new_in = _perturb_deeph_dir(ref_in, tdp / "new_in", scale=0.02)

            # Build cold reference model (with --save-w-ao)
            ref_out = tdp / "ref_out"
            r_ref = _run_cli([
                str(ref_in), "-o", str(ref_out),
                "--target", "count:4", "--kmesh", "4,4,1", "--tolerance-meV", "25", "--save-w-ao",
            ])
            self.assertEqual(r_ref.returncode, 0, f"ref failed: {r_ref.stderr}")

            # Build perturbed model incrementally + adaptive-k-audit!
            inc_out = tdp / "inc_out"
            r_inc = _run_cli([
                str(new_in), "-o", str(inc_out),
                "--target", "count:4", "--kmesh", "4,4,1", "--tolerance-meV", "25",
                "--incremental-from", str(ref_out),
                "--gauge-anchor-gamma", "1e-3",
                "--warm-solve",
                "--adaptive-k-audit",
            ])
            self.assertEqual(r_inc.returncode, 0, f"inc failed: stdout={r_inc.stdout}\nstderr={r_inc.stderr}")
            rep = json.loads((inc_out / "report.json").read_text())
            self.assertTrue(rep["incremental"]["enabled"])
            self.assertFalse(rep["incremental"]["used_cold_fallback"])
            self.assertGreater(rep["incremental"]["min_sv"], 0.99)
            self.assertLess(rep["incremental"]["continuity"]["hr_diff_rel"], 0.05)
            self.assertLess(rep["target_rms_meV"], 25.0)
            self.assertTrue(rep["adaptive_k_audit"]["enabled"])
            self.assertGreater(rep["adaptive_k_audit"]["n_scored"], 0)
            self.assertTrue((inc_out / "adaptive_k_audit.json").is_file())

    def test_rank8_solver_precision_and_n4_distributed_cache(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = _write_2x2_supercell(tdp / "in_mp", break_symmetry=False)

            # 1. Rank 8 --solver-precision fp32-ir-gmres on sparse_interior (16 AO, nb <= 14)
            out_mp = tdp / "out_mp"
            r_mp = _run_cli([
                str(inp), "-o", str(out_mp),
                "--target", "count:8", "--kmesh", "4,4,1", "--tolerance-meV", "50",
                "--backend", "sparse_interior",
                "--solver-precision", "fp32-ir-gmres",
            ])
            self.assertEqual(r_mp.returncode, 0, f"mp failed: {r_mp.stderr}")
            rep_mp = json.loads((out_mp / "report.json").read_text())
            self.assertEqual(rep_mp["solver_precision"]["requested"], "fp32-ir-gmres")
            self.assertEqual(rep_mp["solver_precision"]["effective"], "fp32_ir_gmres")
            self.assertGreater(rep_mp["solver_precision"]["kpoints_solved"], 0)

            # 2. N4 --distributed-nodes 1 --distributed-ranks-per-node 2 using mock CSR-HDF5 solver
            mock_solver = tdp / "mock_dist_solver.py"
            mock_solver.write_text(
                "import sys, h5py, numpy as np\n"
                "from scipy.sparse import csr_matrix\n"
                "from scipy.linalg import eigh\n"
                "in_h5, out_h5 = sys.argv[1], sys.argv[2]\n"
                "with h5py.File(in_h5, 'r') as f:\n"
                "    n = int(f['n'][()]); ef = float(f['ef'][()]); nb = int(f['nb'][()])\n"
                "    H = csr_matrix((f['H_data'][:], f['H_indices'][:], f['H_indptr'][:]), shape=(n, n)).toarray()\n"
                "    S = csr_matrix((f['S_data'][:], f['S_indices'][:], f['S_indptr'][:]), shape=(n, n)).toarray()\n"
                "H = 0.5 * (H + H.conj().T); S = 0.5 * (S + S.conj().T)\n"
                "w, v = eigh(H, S)\n"
                "ord_idx = np.argsort(np.abs(w - ef))[:nb]\n"
                "ord_idx = ord_idx[np.argsort(w[ord_idx])]\n"
                "with h5py.File(out_h5, 'w') as f:\n"
                "    f.create_dataset('energy', data=w[ord_idx])\n"
                "    f.create_dataset('vectors', data=v[:, ord_idx])\n",
                encoding="utf-8",
            )
            out_dist = tdp / "out_dist"
            r_dist = _run_cli(
                [
                    str(inp), "-o", str(out_dist),
                    "--target", "count:8", "--kmesh", "4,4,1", "--tolerance-meV", "50",
                    "--backend", "sparse_interior",
                    "--distributed-nodes", "1",
                    "--distributed-ranks-per-node", "2",
                    "--distributed-solver", "superlu_dist",
                ],
                env_extra={"AW_DISTRIBUTED_CMD": f"{sys.executable} {mock_solver}"},
            )
            self.assertEqual(r_dist.returncode, 0, f"dist failed: {r_dist.stderr}")
            rep_d = json.loads((out_dist / "report.json").read_text())
            self.assertTrue(rep_d["distributed_solve"]["enabled"])
            self.assertEqual(rep_d["distributed_solve"]["total_ranks"], 2)
            self.assertGreater(rep_d["distributed_solve"]["kpoints_solved"], 0)
            self.assertLess(rep_d["distributed_solve"]["max_residual"], 1e-10)


if __name__ == "__main__":
    unittest.main()
