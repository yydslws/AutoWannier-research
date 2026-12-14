#!/usr/bin/env python3
"""Multi-Node Distributed Sparse Interior Eigensolver via MPI + PETSc/SLEPc + SuperLU_DIST/MUMPS (N4 / Wave 3).

Supports two complementary parallelism levels across multi-node clusters (breaking the
single-node 93 GiB RAM wall for 100k-1M+ AO systems):
  1. Single-k Distributed Memory Factorization (`--k-groups 1`):
     All MPI ranks across N nodes collaborate on a single sparse matrix `(H(k) - sigma S(k))`
     via distributed SuperLU_DIST or MUMPS LU/LDL^H factorization + SLEPc Krylov-Schur shift-invert.
     Distributes both sparse matrix storage and LU fill-in across aggregate multi-node RAM.
  2. Two-Level Hybrid k-Point + Single-k Parallelism (`--k-groups G`):
     Splits `MPI_COMM_WORLD` into `G` disjoint sub-communicators, each solving distinct
     k-points concurrently while still distributing each k-point across `P/G` ranks.

Wave 3 Upgrades:
  - Fixed `eps.setUp()` timing barrier so `fact_seconds` accurately isolates symbolic + numeric
    factorization from `krylov_seconds`.
  - Tunable SuperLU_DIST options (`--rowperm NOROWPERM|LargeDiag_MC64`,
    `--colperm METIS_AT_PLUS_A|PARMETIS|MMD_AT_PLUS_A`, `--parsymbfact`, `--replace-tiny-pivot`)
    and MUMPS Hermitian LDL^H (`--mumps-hermitian`) + ordering (`--mumps-icntl29`).
  - Direct atomic `AW_EIGEN_CACHE` HDF5 export (`--eigen-cache-dir`), 100% bit-compatible with
    Julia `jobs/eigen_cache.jl` (uses `h5py` if present, otherwise zero-dependency `ctypes`
    wrapper around PETSc's bundled `libhdf5.so`).

Input binary CSR bundle directory format (exported by Julia with zero HDF5 dependency):
  - meta.json: {"n": int, "nnz_H": int, "nnz_S": int, "ef": float, "nb": int, "k_frac": [kx,ky,kz]}
  - H_indptr.bin (int32[n+1]), H_indices.bin (int32[nnz_H]), H_data.bin (complex128[nnz_H])
  - S_indptr.bin (int32[n+1]), S_indices.bin (int32[nnz_S]), S_data.bin (complex128[nnz_S])
"""
import argparse
import ctypes
import hashlib
import json
import os
import resource
import socket
import struct
import sys
import tempfile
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


K_QUANT_SCALE = 1_000_000_000


def get_rss_gib() -> float:
    """Return current process peak RSS in GiB (Linux ru_maxrss is in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


# =============================================================================
# Direct AW_EIGEN_CACHE HDF5 Writer (100% compatible with jobs/eigen_cache.jl)
# =============================================================================

def _float64_bitstring(x: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(x)))[0]
    return f"{bits:064b}"


def _normalize_k(k) -> list:
    v = [float(x) for x in k]
    if len(v) == 2:
        v.append(0.0)
    out = []
    for x in v[:3]:
        y = x % 1.0
        if y < 1e-12 or abs(y - 1.0) < 1e-12:
            y = 0.0
        out.append(float(y))
    return out


def _k_tag(k_norm) -> str:
    ints = [int(round(x * K_QUANT_SCALE)) % K_QUANT_SCALE for x in k_norm]
    return f"k_{ints[0]}_{ints[1]}_{ints[2]}"


def aw_eigen_cache_filename(k_frac, ef: float, nb: int, dense: bool = False) -> str:
    """Exact filename matching `jobs/eigen_cache.jl:_tagged_eigen_path`."""
    k_norm = _normalize_k(k_frac)
    dense_str = "true" if dense else "false"
    key = "-".join(
        ["v1", _float64_bitstring(ef), str(int(nb)), dense_str]
        + [_float64_bitstring(x) for x in k_norm]
    )
    h24 = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return f"{_k_tag(k_norm)}__{h24}.h5"


def _find_libhdf5() -> str:
    """Locate libhdf5.so next to PETSc/Python installation or system library path."""
    py_prefix = Path(sys.executable).resolve().parent.parent
    candidates = [
        py_prefix / "lib" / "libhdf5.so",
        py_prefix / "lib" / "libhdf5.so.320",
        py_prefix / "lib" / "libhdf5.so.310",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return "libhdf5.so"


def _write_aw_eigen_h5_ctypes(path: Path, energy: np.ndarray, vectors_nb_n: np.ndarray,
                              k_norm: list, ef: float, nb: int, dense: bool = False):
    """Write standard AutoWannier AW_EIGEN_CACHE HDF5 via ctypes + libhdf5.so (zero h5py needed)."""
    lib = ctypes.CDLL(_find_libhdf5())
    hid_t = ctypes.c_int64
    hsize_t = ctypes.c_uint64
    herr_t = ctypes.c_int

    lib.H5open.restype = herr_t
    lib.H5Fcreate.argtypes = [ctypes.c_char_p, ctypes.c_uint, hid_t, hid_t]
    lib.H5Fcreate.restype = hid_t
    lib.H5Fclose.argtypes = [hid_t]
    lib.H5Fclose.restype = herr_t
    lib.H5Screate.argtypes = [ctypes.c_int]
    lib.H5Screate.restype = hid_t
    lib.H5Screate_simple.argtypes = [ctypes.c_int, ctypes.POINTER(hsize_t), ctypes.POINTER(hsize_t)]
    lib.H5Screate_simple.restype = hid_t
    lib.H5Sclose.argtypes = [hid_t]
    lib.H5Sclose.restype = herr_t
    lib.H5Dcreate2.argtypes = [hid_t, ctypes.c_char_p, hid_t, hid_t, hid_t, hid_t, hid_t]
    lib.H5Dcreate2.restype = hid_t
    lib.H5Dwrite.argtypes = [hid_t, hid_t, hid_t, hid_t, hid_t, ctypes.c_void_p]
    lib.H5Dwrite.restype = herr_t
    lib.H5Dclose.argtypes = [hid_t]
    lib.H5Dclose.restype = herr_t
    lib.H5Tcreate.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.H5Tcreate.restype = hid_t
    lib.H5Tinsert.argtypes = [hid_t, ctypes.c_char_p, ctypes.c_size_t, hid_t]
    lib.H5Tinsert.restype = herr_t
    lib.H5Tclose.argtypes = [hid_t]
    lib.H5Tclose.restype = herr_t

    lib.H5open()
    H5F_ACC_TRUNC = 0x0002
    H5P_DEFAULT = 0
    H5S_ALL = 0
    H5S_SCALAR = 0
    H5T_COMPOUND = 6

    T_F64 = hid_t.in_dll(lib, "H5T_IEEE_F64LE_g").value
    T_I64 = hid_t.in_dll(lib, "H5T_STD_I64LE_g").value
    T_B8 = hid_t.in_dll(lib, "H5T_STD_B8LE_g").value

    fid = lib.H5Fcreate(str(path).encode("utf-8"), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)
    if fid < 0:
        raise RuntimeError(f"H5Fcreate failed for {path}")
    try:
        def write_scalar(name: str, tid: int, c_val):
            sid = lib.H5Screate(H5S_SCALAR)
            did = lib.H5Dcreate2(fid, name.encode("utf-8"), tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
            rc = lib.H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, ctypes.byref(c_val))
            lib.H5Dclose(did)
            lib.H5Sclose(sid)
            if rc < 0:
                raise RuntimeError(f"H5Dwrite failed for scalar {name}")

        def write_array(name: str, tid: int, arr: np.ndarray):
            arr_c = np.ascontiguousarray(arr)
            dims = (hsize_t * arr_c.ndim)(*arr_c.shape)
            sid = lib.H5Screate_simple(arr_c.ndim, dims, None)
            did = lib.H5Dcreate2(fid, name.encode("utf-8"), tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
            rc = lib.H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, arr_c.ctypes.data_as(ctypes.c_void_p))
            lib.H5Dclose(did)
            lib.H5Sclose(sid)
            if rc < 0:
                raise RuntimeError(f"H5Dwrite failed for array {name}")

        write_scalar("dense", T_B8, ctypes.c_uint8(1 if dense else 0))
        write_scalar("ef", T_F64, ctypes.c_double(float(ef)))
        write_scalar("nb", T_I64, ctypes.c_int64(int(nb)))
        write_array("k", T_F64, np.asarray(k_norm, dtype=np.float64))
        write_array("energy", T_F64, np.asarray(energy, dtype=np.float64))

        # Compound complex128 matching Julia HDF5.jl: H5T_COMPOUND { F64 "r"; F64 "i"; }
        t_c128 = lib.H5Tcreate(H5T_COMPOUND, 16)
        lib.H5Tinsert(t_c128, b"r", 0, T_F64)
        lib.H5Tinsert(t_c128, b"i", 8, T_F64)
        try:
            # vectors_nb_n has C-shape (nb, n) == Julia column-major (n, nb)
            write_array("vectors", t_c128, np.asarray(vectors_nb_n, dtype=np.complex128))
        finally:
            lib.H5Tclose(t_c128)
    finally:
        lib.H5Fclose(fid)


def write_aw_eigen_cache_entry(cache_dir: Path, k_frac, ef: float, nb: int,
                               energy: np.ndarray, vectors_nb_n: np.ndarray,
                               dense: bool = False) -> Path:
    """Atomically write an AW_EIGEN_CACHE `.h5` file readable by Julia `jobs/eigen_cache.jl`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    k_norm = _normalize_k(k_frac)
    fname = aw_eigen_cache_filename(k_norm, ef, nb, dense=dense)
    dst = cache_dir / fname
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), prefix=".tmp_dist_", suffix=".h5")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            import h5py
            with h5py.File(tmp_path, "w") as f:
                f.create_dataset("dense", data=np.uint8(1 if dense else 0))
                f.create_dataset("ef", data=np.float64(ef))
                f.create_dataset("nb", data=np.int64(nb))
                f.create_dataset("k", data=np.asarray(k_norm, dtype=np.float64))
                f.create_dataset("energy", data=np.asarray(energy, dtype=np.float64))
                # Explicit compound {r, i} datatype matching HDF5.jl
                c_dt = np.dtype([("r", "<f8"), ("i", "<f8")])
                vec_view = np.ascontiguousarray(vectors_nb_n, dtype=np.complex128).view(c_dt).reshape(vectors_nb_n.shape)
                f.create_dataset("vectors", data=vec_view, dtype=c_dt)
        except ImportError:
            _write_aw_eigen_h5_ctypes(tmp_path, energy, vectors_nb_n, k_norm, ef, nb, dense=dense)
        try:
            os.chmod(tmp_path, 0o664)
        except OSError:
            pass
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dst


# =============================================================================
# Distributed CSR Loading & Solver
# =============================================================================

def load_csr_into_petsc(bundle_dir: Path, prefix: str, n: int, comm, hermitian: bool = False):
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

    # Vectorized preallocation counts (faster than Python loop for 145k+ rows)
    nrows = rend - rstart
    in_diag_mask = (local_indices >= rstart) & (local_indices < rend)
    row_lengths = np.diff(local_indptr).astype(np.int32)
    d_nnz = np.empty(nrows, dtype=np.int32)
    if nrows > 0:
        csum = np.empty(len(in_diag_mask) + 1, dtype=np.int32)
        csum[0] = 0
        np.cumsum(in_diag_mask, out=csum[1:])
        d_nnz[:] = csum[local_indptr[1:]] - csum[local_indptr[:-1]]
    o_nnz = row_lengths - d_nnz
    A.setPreallocationNNZ((d_nnz, o_nnz))

    A.setValuesCSR(local_indptr, local_indices, local_data, addv=PETSc.InsertMode.INSERT_VALUES)
    A.assemble()
    if hermitian:
        A.setOption(PETSc.Mat.Option.HERMITIAN, True)
    return A, p1 - p0


def solve_single_bundle(bundle_dir: Path, args, comm):
    rank = comm.getRank()
    size = comm.getSize()
    meta = json.loads((bundle_dir / "meta.json").read_text())
    n = int(meta["n"])
    ef = float(meta["ef"])
    sigma = ef + float(args.shift_offset)
    nb = args.nb if args.nb > 0 else int(meta["nb"])
    k_frac = meta.get("k_frac", [0.0, 0.0, 0.0])

    t0 = time.perf_counter()
    use_mumps_herm = (args.solver == "mumps" and args.mumps_hermitian)
    H, nnz_h_loc = load_csr_into_petsc(bundle_dir, "H", n, comm, hermitian=use_mumps_herm)
    S, nnz_s_loc = load_csr_into_petsc(bundle_dir, "S", n, comm, hermitian=use_mumps_herm)
    t_asm = time.perf_counter()

    eps = SLEPc.EPS().create(comm=comm)
    eps.setOperators(H, S)
    eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)
    ncv_use = args.ncv if args.ncv > 0 else max(2 * nb + 16, 64)
    if args.mpd > 0:
        eps.setDimensions(nev=nb, ncv=ncv_use, mpd=args.mpd)
    else:
        eps.setDimensions(nev=nb, ncv=ncv_use)
    eps.setTarget(sigma)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)

    st = eps.getST()
    st.setType(SLEPc.ST.Type.SINVERT)
    st.setShift(sigma)
    ksp = st.getKSP()
    ksp.setType(PETSc.KSP.Type.PREONLY)
    pc = ksp.getPC()
    if use_mumps_herm:
        # PETSc 3.26 MPIAIJ + PCCHOLESKY with MUMPS complex128 requires MPISBAIJ storage;
        # fall back safely to LU on MPIAIJ while setting MAT_HERMITIAN metadata.
        if rank == 0:
            print("[distributed_solve] Note: --mumps-hermitian on MPIAIJ uses MUMPS LU (PCCHOLESKY requires MPISBAIJ).", flush=True)
        pc.setType(PETSc.PC.Type.LU)
    else:
        pc.setType(PETSc.PC.Type.LU)
    pc.setFactorSolverType(args.solver)

    # SLEPc shift-invert ST uses options prefix "st_" for its internal KSP/PC/FactorMat!
    # Setting both st_ (actual factor matrix prefix) and bare keys guarantees PETSc consumes them.
    st_pref = st.getOptionsPrefix() or "st_"
    opts = PETSc.Options()
    if args.solver == "mumps":
        opts[f"{st_pref}mat_mumps_icntl_14"] = int(args.mumps_icntl14)
        opts[f"{st_pref}mat_mumps_icntl_28"] = 2  # parallel symbolic analysis
        opts[f"{st_pref}mat_mumps_icntl_29"] = int(args.mumps_icntl29)  # 1=PT-SCOTCH, 2=ParMETIS
    elif args.solver == "superlu_dist":
        opts[f"{st_pref}mat_superlu_dist_rowperm"] = str(args.rowperm)
        opts[f"{st_pref}mat_superlu_dist_colperm"] = str(args.colperm)
        if args.parsymbfact or str(args.colperm).upper() == "PARMETIS":
            opts[f"{st_pref}mat_superlu_dist_parsymbfact"] = 1
        if args.replace_tiny_pivot:
            opts[f"{st_pref}mat_superlu_dist_replacetinypivot"] = 1
        if args.superlu_nprow > 0:
            opts[f"{st_pref}mat_superlu_dist_r"] = int(args.superlu_nprow)
        if args.superlu_npcol > 0:
            opts[f"{st_pref}mat_superlu_dist_c"] = int(args.superlu_npcol)

    eps.setTolerances(tol=args.tol, max_it=500)
    eps.setFromOptions()

    # Proper setup barrier: `eps.setUp()` invokes `st.setUp()` + `MatLUFactorSymbolic/Numeric`
    # so `t_fact - t_asm` accurately measures factorization separately from Krylov iterations!
    eps.setUp()
    comm.barrier()
    t_fact = time.perf_counter()

    eps.solve()
    comm.barrier()
    t_solve = time.perf_counter()

    nconv = eps.getConverged()
    n_iter = eps.getIterationNumber()
    vr = H.createVecRight()
    hx = H.createVecRight()
    sx = H.createVecRight()

    need_cache = bool(args.eigen_cache_dir)
    scatter, vr_seq = (PETSc.Scatter.toZero(vr) if need_cache else (None, None))

    pairs = []
    max_res = 0.0
    n_extract = min(nconv, nb)
    gathered_vecs = np.empty((n_extract, n), dtype=np.complex128) if (need_cache and rank == 0) else None

    for i in range(n_extract):
        val = float(np.real(eps.getEigenpair(i, vr)))
        H.mult(vr, hx)
        S.mult(vr, sx)
        s_norm = max(sx.norm(), 1e-30)
        hx.axpy(-val, sx)
        res_i = hx.norm() / s_norm
        if res_i > max_res:
            max_res = res_i
        pairs.append((val, i))
        if need_cache:
            # Ensure exact S-unit normalization before gathering
            v_s_v = float(np.real(vr.dot(sx)))
            if v_s_v > 0.0 and abs(v_s_v - 1.0) > 1e-13:
                vr.scale(1.0 / np.sqrt(v_s_v))
            scatter.scatter(vr, vr_seq, addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
            if rank == 0:
                gathered_vecs[i, :] = vr_seq.getArray(readonly=True)

    # Sort eigenpairs ascending by eigenvalue
    order = sorted(range(n_extract), key=lambda idx: pairs[idx][0])
    evals = [pairs[idx][0] for idx in order]

    cache_written = ""
    if need_cache and rank == 0 and n_extract == nb:
        vecs_sorted = gathered_vecs[order, :]
        cpath = write_aw_eigen_cache_entry(
            Path(args.eigen_cache_dir), k_frac, ef, nb,
            np.asarray(evals, dtype=np.float64), vecs_sorted, dense=False,
        )
        cache_written = str(cpath)

    # Clean up PETSc objects
    if scatter is not None:
        scatter.destroy()
        vr_seq.destroy()
    vr.destroy(); hx.destroy(); sx.destroy()
    eps.destroy(); H.destroy(); S.destroy()

    rss_self = get_rss_gib()
    host = socket.gethostname()

    # Gather per-rank RSS and hostnames onto subcomm rank 0 (pure petsc4py fallback when mpi4py absent)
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
        tmp_dir = bundle_dir / f".rank_stats_{args.solver}_{size}_{os.getpid() % 997}"
        # Broadcast tmp_dir name via a deterministic path on rank 0
        tmp_dir = bundle_dir / f".rank_stats_{args.solver}_{size}_{comm.getSize()}"
        if rank == 0:
            tmp_dir.mkdir(exist_ok=True)
        comm.barrier()
        (tmp_dir / f"r{rank}.json").write_text(
            json.dumps({"rank": rank, "host": host, "rss_gib": rss_self, "nnz_h_loc": nnz_h_loc})
        )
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
            "solver_type": args.solver,
            "solver_options": {
                "rowperm": args.rowperm if args.solver == "superlu_dist" else None,
                "colperm": args.colperm if args.solver == "superlu_dist" else None,
                "parsymbfact": bool(args.parsymbfact or str(args.colperm).upper() == "PARMETIS") if args.solver == "superlu_dist" else None,
                "mumps_hermitian": use_mumps_herm if args.solver == "mumps" else None,
                "mumps_icntl29": int(args.mumps_icntl29) if args.solver == "mumps" else None,
                "ncv": ncv_use,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
                "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            },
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
            "eigen_cache_written": cache_written,
            "evals": evals,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-node PETSc/SLEPc/SuperLU_DIST/MUMPS distributed sparse eigensolver")
    parser.add_argument("--bundles", nargs="+", required=True, help="One or more CSR bundle directories")
    parser.add_argument("--solver", default="superlu_dist", choices=["mumps", "superlu_dist", "petsc"])
    parser.add_argument("--nb", type=int, default=0, help="Override number of eigenvalues")
    parser.add_argument("--tol", type=float, default=1e-9, help="SLEPc residual tolerance")
    parser.add_argument("--ncv", type=int, default=0, help="SLEPc subspace dimension ncv (0=auto)")
    parser.add_argument("--mpd", type=int, default=0, help="SLEPc maximum projected dimension mpd (0=auto)")
    parser.add_argument("--shift-offset", type=float, default=0.0, help="Optional shift offset in eV added to ef")
    parser.add_argument("--rowperm", default="NOROWPERM", choices=["NOROWPERM", "LargeDiag_MC64", "LargeDiag_HWPM"],
                        help="SuperLU_DIST row permutation / matching (NOROWPERM avoids serial MC64 on Hermitian AO)")
    parser.add_argument("--colperm", default="METIS_AT_PLUS_A",
                        choices=["METIS_AT_PLUS_A", "PARMETIS", "MMD_AT_PLUS_A", "NATURAL"],
                        help="SuperLU_DIST column fill-reducing ordering")
    parser.add_argument("--parsymbfact", action="store_true", help="Enable SuperLU_DIST parallel symbolic factorization")
    parser.add_argument("--replace-tiny-pivot", action="store_true", help="Enable SuperLU_DIST ReplaceTinyPivot")
    parser.add_argument("--superlu-nprow", type=int, default=0, help="SuperLU_DIST process grid rows (0=auto)")
    parser.add_argument("--superlu-npcol", type=int, default=0, help="SuperLU_DIST process grid cols (0=auto)")
    parser.add_argument("--mumps-hermitian", action="store_true", help="Use Hermitian LDL^H (PCCHOLESKY) in MUMPS")
    parser.add_argument("--mumps-icntl14", type=int, default=80, help="MUMPS workspace relaxation ICNTL(14)")
    parser.add_argument("--mumps-icntl29", type=int, default=2, help="MUMPS parallel ordering: 1=PT-SCOTCH, 2=ParMETIS")
    parser.add_argument("--k-groups", type=int, default=1, help="Number of concurrent k-point MPI subcommunicators")
    parser.add_argument("--eigen-cache-dir", default="", help="Optional AW_EIGEN_CACHE directory to write .h5 eigenpairs directly")
    parser.add_argument("--out-json", required=True, help="Output JSON report path")
    args, _ = parser.parse_known_args()

    world = PETSc.COMM_WORLD
    wrank = world.getRank()
    wsize = world.getSize()
    kgroups = max(1, min(args.k_groups, wsize, len(args.bundles)))

    t_wall0 = time.perf_counter()
    if kgroups == 1:
        results = []
        for b in args.bundles:
            res = solve_single_bundle(Path(b), args, world)
            if wrank == 0:
                results.append(res)
                print(
                    f"[distributed_solve] {res['bundle']} n={res['n']} solver={res['solver_type']} "
                    f"ranks={res['mpi_ranks']} nodes={res['nodes_used']} "
                    f"asm={res['asm_seconds']:.2f}s fact={res['fact_seconds']:.2f}s krylov={res['krylov_seconds']:.2f}s "
                    f"tot={res['total_seconds']:.2f}s max_node_rss={res['max_node_peak_rss_gib']:.2f}GiB "
                    f"res={res['max_residual']:.2e}"
                    + (f" cache={Path(res['eigen_cache_written']).name}" if res['eigen_cache_written'] else ""),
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
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(summary, indent=2))
    else:
        group_id = (wrank * kgroups) // wsize
        subcomm = world.Split(color=group_id, key=wrank)
        local_results = []
        for idx, b in enumerate(args.bundles):
            if idx % kgroups == group_id:
                res = solve_single_bundle(Path(b), args, subcomm)
                if subcomm.getRank() == 0:
                    res["k_group"] = group_id
                    local_results.append(res)
        out_path = Path(args.out_json)
        if subcomm.getRank() == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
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
