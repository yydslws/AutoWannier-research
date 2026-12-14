#!/usr/bin/env python3
"""Multi-Node Distributed Sparse Interior Eigensolver via MPI + PETSc/SLEPc + MUMPS/SuperLU_DIST (N4).

Supports two complementary parallelism levels across multi-node clusters (breaking the
single-node 93 GiB RAM wall for 100k-1M+ AO systems):
  1. Single-k Distributed Memory Factorization (`--k-groups 1`):
     All MPI ranks across N nodes collaborate on a single sparse matrix `(H(k) - sigma S(k))`
     via distributed MUMPS or SuperLU_DIST LU factorization + SLEPc Krylov-Schur shift-invert.
     Distributes both sparse matrix storage and LU fill-in across aggregate multi-node RAM.
  2. Two-Level Hybrid k-Point + Single-k Parallelism (`--k-groups G`):
     Splits `MPI_COMM_WORLD` into `G` disjoint sub-communicators, each solving distinct
     k-points concurrently while still distributing each k-point across `P/G` ranks.

Input binary CSR bundle directory format (exported by Julia with zero HDF5 dependency):
  - meta.json: {"n": int, "nnz_H": int, "nnz_S": int, "ef": float, "nb": int}
  - H_indptr.bin (int32[n+1]), H_indices.bin (int32[nnz_H]), H_data.bin (complex128[nnz_H])
  - S_indptr.bin (int32[n+1]), S_indices.bin (int32[nnz_S]), S_data.bin (complex128[nnz_S])
"""
import argparse
import json
import os
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np
import petsc4py
import slepc4py

# Initialize PETSc/SLEPc before importing modules
petsc4py.init(sys.argv)
slepc4py.init(sys.argv)
from petsc4py import PETSc
from slepc4py import SLEPc


def get_rss_gib() -> float:
    """Return current process peak RSS in GiB (Linux ru_maxrss is in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def load_csr_into_petsc(bundle_dir: Path, prefix: str, n: int, comm):
    """Assemble distributed PETSc MPIAIJ matrix directly from binary CSR files.
    Each rank reads only its owned row slice [rstart, rend) via memmap — avoiding
    full-matrix duplication on every rank!
    """
    A = PETSc.Mat().create(comm=comm)
    A.setType(PETSc.Mat.Type.AIJ)
    A.setSizes([n, n])
    A.setFromOptions()
    A.setUp()
    rstart, rend = A.getOwnershipRange()

    indptr = np.memmap(bundle_dir / f"{prefix}_indptr.bin", dtype=np.int32, mode="r")
    indices = np.memmap(bundle_dir / f"{prefix}_indices.bin", dtype=np.int32, mode="r")
    data = np.memmap(bundle_dir / f"{prefix}_data.bin", dtype=np.complex128, mode="r")

    local_indptr = np.array(indptr[rstart : rend + 1], dtype=np.int32)
    p0 = int(local_indptr[0])
    p1 = int(local_indptr[-1])
    local_indptr -= p0
    local_indices = np.array(indices[p0:p1], dtype=np.int32)
    local_data = np.array(data[p0:p1], dtype=np.complex128)

    # Preallocate exact diagonal/off-diagonal nonzeros for fast zero-realloc assembly
    d_nnz = np.empty(rend - rstart, dtype=np.int32)
    o_nnz = np.empty(rend - rstart, dtype=np.int32)
    for row in range(rend - rstart):
        cols = local_indices[local_indptr[row] : local_indptr[row + 1]]
        in_diag = int(np.count_nonzero((cols >= rstart) & (cols < rend)))
        d_nnz[row] = in_diag
        o_nnz[row] = len(cols) - in_diag
    A.setPreallocationNNZ((d_nnz, o_nnz))

    # Bulk CSR insertion for owned rows
    A.setValuesCSR(local_indptr, local_indices, local_data, addv=PETSc.InsertMode.INSERT_VALUES)
    A.assemble()
    return A, p1 - p0


def solve_single_bundle(bundle_dir: Path, solver_type: str, nb_override: int, tol: float, comm):
    rank = comm.getRank()
    size = comm.getSize()
    meta = json.loads((bundle_dir / "meta.json").read_text())
    n = int(meta["n"])
    ef = float(meta["ef"])
    nb = nb_override if nb_override > 0 else int(meta["nb"])

    t0 = time.perf_counter()
    H, nnz_h_loc = load_csr_into_petsc(bundle_dir, "H", n, comm)
    S, nnz_s_loc = load_csr_into_petsc(bundle_dir, "S", n, comm)
    t_asm = time.perf_counter()

    eps = SLEPc.EPS().create(comm=comm)
    eps.setOperators(H, S)
    eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)
    eps.setDimensions(nev=nb, ncv=max(2 * nb + 16, 64))
    eps.setTarget(ef)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
    st = eps.getST()
    st.setType(SLEPc.ST.Type.SINVERT)
    st.setShift(ef)
    ksp = st.getKSP()
    ksp.setType(PETSc.KSP.Type.PREONLY)
    pc = ksp.getPC()
    pc.setType(PETSc.PC.Type.LU)
    pc.setFactorSolverType(solver_type)

    # Configure MUMPS workspace relaxation (ICNTL(14)=80%) & parallel symbolic analysis if available
    if solver_type == "mumps":
        opts = PETSc.Options()
        opts["mat_mumps_icntl_14"] = 80
        opts["mat_mumps_icntl_28"] = 2   # parallel symbolic analysis
        opts["mat_mumps_icntl_29"] = 2   # ParMETIS / PT-SCOTCH ordering

    eps.setTolerances(tol=tol, max_it=500)
    eps.setFromOptions()

    # Separate factorization time (st.setUp) from Krylov-Schur iteration time!
    st.setUp()
    t_fact = time.perf_counter()

    eps.solve()
    t_solve = time.perf_counter()

    nconv = eps.getConverged()
    n_iter = eps.getIterationNumber()
    vr = H.createVecRight()
    hx = H.createVecRight()
    sx = H.createVecRight()

    evals = []
    max_res = 0.0
    for i in range(min(nconv, nb)):
        val = float(np.real(eps.getEigenpair(i, vr)))
        evals.append(val)
        H.mult(vr, hx)
        S.mult(vr, sx)
        s_norm = max(sx.norm(), 1e-30)
        hx.axpy(-val, sx)
        res_i = hx.norm() / s_norm
        if res_i > max_res:
            max_res = res_i
    evals.sort()

    # Clean up PETSc objects
    vr.destroy(); hx.destroy(); sx.destroy()
    eps.destroy(); H.destroy(); S.destroy()

    rss_self = get_rss_gib()
    host = socket.gethostname()

    # Gather per-rank RSS and hostnames onto subcomm rank 0
    mpi_comm = None
    if hasattr(comm, "tompi4py"):
        try:
            mpi_comm = comm.tompi4py()
        except Exception:
            mpi_comm = None
    per_rank_info = None
    if mpi_comm is not None:
        per_rank_info = mpi_comm.gather((rank, host, rss_self, nnz_h_loc), root=0)
    else:
        # Pure petsc4py fallback without mpi4py: write per-rank temp file and barrier
        tmp_dir = bundle_dir / f".rank_stats_{solver_type}_{size}"
        if rank == 0:
            tmp_dir.mkdir(exist_ok=True)
        comm.barrier()
        (tmp_dir / f"r{rank}.json").write_text(json.dumps({"rank": rank, "host": host, "rss_gib": rss_self, "nnz_h_loc": nnz_h_loc}))
        comm.barrier()
        if rank == 0:
            per_rank_info = []
            for r in range(size):
                d = json.loads((tmp_dir / f"r{r}.json").read_text())
                per_rank_info.append((d["rank"], d["host"], d["rss_gib"], d["nnz_h_loc"]))
            for f in tmp_dir.glob("*.json"):
                f.unlink(missing_ok=True)
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

    result = None
    if rank == 0:
        node_rss = {}
        node_ranks = {}
        for _, h, rss, _ in per_rank_info:
            node_rss[h] = node_rss.get(h, 0.0) + rss
            node_ranks[h] = node_ranks.get(h, 0) + 1
        result = {
            "bundle": str(bundle_dir.name),
            "n": n,
            "nb_requested": nb,
            "n_converged": nconv,
            "solver_type": solver_type,
            "mpi_ranks": size,
            "nodes_used": len(node_rss),
            "node_ranks": node_ranks,
            "per_node_peak_rss_gib": node_rss,
            "max_node_peak_rss_gib": max(node_rss.values()),
            "sum_peak_rss_gib": sum(node_rss.values()),
            "max_rank_peak_rss_gib": max(x[2] for x in per_rank_info),
            "asm_seconds": t_asm - t0,
            "fact_seconds": t_fact - t_asm,
            "krylov_seconds": t_solve - t_fact,
            "total_seconds": t_solve - t0,
            "slepc_iters": int(n_iter),
            "max_residual": float(max_res),
            "evals": evals,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-node PETSc/SLEPc/MUMPS distributed sparse eigensolver")
    parser.add_argument("--bundles", nargs="+", required=True, help="One or more CSR bundle directories")
    parser.add_argument("--solver", default="mumps", choices=["mumps", "superlu_dist", "petsc"])
    parser.add_argument("--nb", type=int, default=0, help="Override number of eigenvalues")
    parser.add_argument("--tol", type=float, default=1e-9, help="SLEPc residual tolerance")
    parser.add_argument("--k-groups", type=int, default=1, help="Number of concurrent k-point MPI subcommunicators")
    parser.add_argument("--out-json", required=True, help="Output JSON report path")
    # Parse only known args so PETSc flags pass through
    args, _ = parser.parse_known_args()

    world = PETSc.COMM_WORLD
    wrank = world.getRank()
    wsize = world.getSize()
    kgroups = max(1, min(args.k_groups, wsize, len(args.bundles)))

    t_wall0 = time.perf_counter()
    if kgroups == 1:
        results = []
        for b in args.bundles:
            res = solve_single_bundle(Path(b), args.solver, args.nb, args.tol, world)
            if wrank == 0:
                results.append(res)
                print(
                    f"[distributed_solve] {res['bundle']} n={res['n']} solver={res['solver_type']} "
                    f"ranks={res['mpi_ranks']} nodes={res['nodes_used']} "
                    f"asm={res['asm_seconds']:.2f}s fact={res['fact_seconds']:.2f}s krylov={res['krylov_seconds']:.2f}s "
                    f"tot={res['total_seconds']:.2f}s max_node_rss={res['max_node_peak_rss_gib']:.2f}GiB "
                    f"res={res['max_residual']:.2e}",
                    flush=True,
                )
        world.barrier()
        t_wall = time.perf_counter() - t_wall0
        if wrank == 0:
            summary = {
                "mode": "single_k_distributed",
                "k_groups": 1,
                "world_ranks": wsize,
                "wall_seconds": t_wall,
                "runs": results,
            }
            Path(args.out_json).write_text(json.dumps(summary, indent=2))
    else:
        # Two-level split: split world into kgroups disjoint subcommunicators
        # Assign contiguous ranks so each group sits on distinct node(s) when block-mapped
        group_id = (wrank * kgroups) // wsize
        subcomm = world.Split(color=group_id, key=wrank)
        local_results = []
        for idx, b in enumerate(args.bundles):
            if idx % kgroups == group_id:
                res = solve_single_bundle(Path(b), args.solver, args.nb, args.tol, subcomm)
                if subcomm.getRank() == 0:
                    res["k_group"] = group_id
                    local_results.append(res)
        # Write per-group results to temp files and merge on world rank 0
        out_path = Path(args.out_json)
        if subcomm.getRank() == 0:
            (out_path.parent / f".tmp_grp_{group_id}.json").write_text(json.dumps(local_results))
        world.barrier()
        t_wall = time.perf_counter() - t_wall0
        if wrank == 0:
            all_runs = []
            for g in range(kgroups):
                tf = out_path.parent / f".tmp_grp_{g}.json"
                all_runs.extend(json.loads(tf.read_text()))
                tf.unlink(missing_ok=True)
            summary = {
                "mode": "two_level_multi_k_distributed",
                "k_groups": kgroups,
                "world_ranks": wsize,
                "wall_seconds": t_wall,
                "runs": all_runs,
            }
            out_path.write_text(json.dumps(summary, indent=2))
            print(
                f"[distributed_solve] TWO-LEVEL kgroups={kgroups} world_ranks={wsize} "
                f"solved {len(all_runs)} k-points in wall={t_wall:.2f}s",
                flush=True,
            )
        subcomm.destroy()


if __name__ == "__main__":
    main()
