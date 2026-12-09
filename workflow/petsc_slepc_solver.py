#!/usr/bin/env python3
"""External PETSc/SLEPc shift-and-invert generalized Hermitian eigensolver (BSD-2 stack).
Supports both single-rank and multi-rank / multi-node MPI execution (MUMPS / SuperLU_DIST).

Protocol:
  [mpirun -np P] petsc_slepc_solver.py <input.(h5|npz)> <output.(h5|npz)> [petsc_opts...]
Input arrays:
  H_indptr, H_indices, H_data (CSR complex128, n x n Hermitian)
  S_indptr, S_indices, S_data (CSR complex128, n x n HPD)
  n (int), ef (float64), nb (int)
Output arrays (written on rank 0):
  energy (float64, nb), vectors (complex128, n x nb, S-orthonormal)
"""
import sys, time, numpy as np
import petsc4py
petsc4py.init(sys.argv[3:])
from petsc4py import PETSc
from slepc4py import SLEPc


def read_bundle(path):
    if path.endswith(".npz"):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    import h5py
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in f.keys()}


def write_bundle(path, evals, evecs):
    if path.endswith(".npz"):
        np.savez(path, energy=evals, vectors=evecs)
        return
    import h5py
    with h5py.File(path, "w") as f:
        f.create_dataset("energy", data=evals)
        f.create_dataset("vectors", data=evecs)


def make_petsc_mat(bundle, prefix, n, comm):
    indptr = np.asarray(bundle[f"{prefix}_indptr"], dtype=PETSc.IntType)
    indices = np.asarray(bundle[f"{prefix}_indices"], dtype=PETSc.IntType)
    data = np.asarray(bundle[f"{prefix}_data"], dtype=np.complex128)
    if comm.size == 1:
        M = PETSc.Mat().createAIJ(size=(n, n), csr=(indptr, indices, data), comm=comm)
        M.assemble()
        return M
    M = PETSc.Mat().create(comm=comm)
    M.setType(PETSc.Mat.Type.MPIAIJ)
    M.setSizes(((PETSc.DECIDE, n), (PETSc.DECIDE, n)))
    M.setUp()
    rstart, rend = M.getOwnershipRange()
    local_indptr = (indptr[rstart:rend + 1] - indptr[rstart]).astype(PETSc.IntType, copy=True)
    p0, p1 = int(indptr[rstart]), int(indptr[rend])
    local_indices = indices[p0:p1].astype(PETSc.IntType, copy=True)
    local_data = data[p0:p1].astype(np.complex128, copy=True)
    M.setPreallocationCSR((local_indptr, local_indices, local_data))
    M.assemble()
    return M


def main():
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: petsc_slepc_solver.py <input.(h5|npz)> <output.(h5|npz)> [petsc_opts...]\n")
        sys.exit(2)
    comm = PETSc.COMM_WORLD
    rank = comm.getRank()
    size = comm.getSize()
    t0 = time.perf_counter()

    bundle = read_bundle(sys.argv[1])
    n = int(np.asarray(bundle["n"]).item())
    ef = float(np.asarray(bundle["ef"]).item())
    nb = int(np.asarray(bundle["nb"]).item())
    H = make_petsc_mat(bundle, "H", n, comm)
    S = make_petsc_mat(bundle, "S", n, comm)
    t_asm = time.perf_counter()

    eps = SLEPc.EPS().create(comm=comm)
    eps.setOperators(H, S)
    eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)
    eps.setDimensions(nev=nb)
    eps.setTarget(ef)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
    st = eps.getST()
    st.setType(SLEPc.ST.Type.SINVERT)
    st.setShift(ef)
    ksp = st.getKSP()
    ksp.setType(PETSc.KSP.Type.PREONLY)
    pc = ksp.getPC()
    pc.setType(PETSc.PC.Type.LU)
    if size > 1:
        pc.setFactorSolverType("mumps")
    eps.setTolerances(tol=1e-11, max_it=1000)
    eps.setFromOptions()
    eps.solve()
    t_solve = time.perf_counter()

    nconv = eps.getConverged()
    if nconv < nb:
        raise RuntimeError(f"SLEPc converged only {nconv}/{nb} eigenpairs")

    vr = H.createVecRight()
    scatter, vseq = PETSc.Scatter.toZero(vr)
    evals = []
    evecs = np.zeros((n, nb), dtype=np.complex128) if rank == 0 else None
    for i in range(nb):
        val = eps.getEigenpair(i, vr)
        evals.append(float(np.real(val)))
        scatter.scatter(vr, vseq, addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
        if rank == 0:
            evecs[:, i] = vseq.getArray(readonly=True)
    if rank == 0:
        order = np.argsort(evals)
        evals_arr = np.asarray(evals, dtype=np.float64)[order]
        evecs = evecs[:, order]
        write_bundle(sys.argv[2], evals_arr, evecs)
        PETSc.Sys.Print(
            f"[petsc_slepc_solver] ranks={size} n={n} nb={nb} "
            f"asm={t_asm - t0:.2f}s solve={t_solve - t_asm:.2f}s total={time.perf_counter() - t0:.2f}s",
            comm=comm,
        )


if __name__ == "__main__":
    main()
