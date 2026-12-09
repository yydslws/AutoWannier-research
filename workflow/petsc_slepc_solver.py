#!/usr/bin/env python3
"""External PETSc/SLEPc shift-and-invert generalized Hermitian eigensolver (BSD-2 stack).
Protocol:
  petsc_slepc_solver.py <input.(h5|npz)> <output.(h5|npz)> [petsc_opts...]
Input arrays:
  H_indptr, H_indices, H_data (CSR complex128, n x n Hermitian)
  S_indptr, S_indices, S_data (CSR complex128, n x n HPD)
  n (int), ef (float64), nb (int)
Output arrays:
  energy (float64, nb), vectors (complex128, n x nb, S-orthonormal)
"""
import sys, numpy as np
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


def make_petsc_mat(bundle, prefix, n):
    indptr = np.asarray(bundle[f"{prefix}_indptr"], dtype=PETSc.IntType)
    indices = np.asarray(bundle[f"{prefix}_indices"], dtype=PETSc.IntType)
    data = np.asarray(bundle[f"{prefix}_data"], dtype=np.complex128)
    M = PETSc.Mat().createAIJ(size=(n, n), csr=(indptr, indices, data))
    M.assemble()
    return M


def main():
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: petsc_slepc_solver.py <input.(h5|npz)> <output.(h5|npz)> [petsc_opts...]\n")
        sys.exit(2)
    bundle = read_bundle(sys.argv[1])
    n = int(np.asarray(bundle["n"]).item())
    ef = float(np.asarray(bundle["ef"]).item())
    nb = int(np.asarray(bundle["nb"]).item())
    H = make_petsc_mat(bundle, "H", n)
    S = make_petsc_mat(bundle, "S", n)

    eps = SLEPc.EPS().create()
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
    eps.setTolerances(tol=1e-11, max_it=1000)
    eps.setFromOptions()
    eps.solve()

    nconv = eps.getConverged()
    if nconv < nb:
        raise RuntimeError(f"SLEPc converged only {nconv}/{nb} eigenpairs")
    evals = []
    evecs = np.zeros((n, nb), dtype=np.complex128)
    vr = H.createVecRight()
    for i in range(nb):
        val = eps.getEigenpair(i, vr)
        evals.append(float(np.real(val)))
        evecs[:, i] = vr.getArray(readonly=True)
    order = np.argsort(evals)
    evals = np.asarray(evals, dtype=np.float64)[order]
    evecs = evecs[:, order]
    write_bundle(sys.argv[2], evals, evecs)


if __name__ == "__main__":
    main()
