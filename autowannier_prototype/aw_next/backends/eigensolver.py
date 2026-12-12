"""Pluggable generalized Hermitian eigensolver backends (Dense SciPy + LDL^T, Sparse Shift-Invert, External Subprocess)."""
from __future__ import annotations

import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..adapters.deeph import HAS_H5PY, h5py
from ..ir import (
    AWError,
    ERR_BACKEND_UNAVAILABLE,
    ERR_INERTIA_UNAVAILABLE,
    ERR_RUNTIME,
    ERR_USAGE,
)


@dataclass
class EigenResult:
    energies: np.ndarray  # shape (nb,), ascending float64
    vectors: np.ndarray   # shape (n_ao, nb), S-orthonormal complex128
    is_full_spectrum: bool
    solver_name: str
    inertia_below: Optional[int] = None
    band_offset: Optional[int] = None  # 0-based global band index of energies[0] when known


def ldl_inertia_below(H: np.ndarray, S: np.ndarray, shift: float) -> int:
    """Compute exact number of generalized eigenvalues < shift via Bunch-Kaufman LDL^H factorization."""
    A = np.asarray(H, dtype=np.complex128) - float(shift) * np.asarray(S, dtype=np.complex128)
    A = 0.5 * (A + A.conj().T)
    n = A.shape[0]
    if n == 0:
        return 0
    _, d, _ = la.ldl(A, hermitian=True)
    neg = 0
    i = 0
    while i < n:
        if i + 1 < n and abs(d[i, i + 1]) > 0.0:
            a = float(np.real(d[i, i]))
            c = float(np.real(d[i + 1, i + 1]))
            b = d[i, i + 1]
            det = a * c - float(np.real(b * np.conj(b)))
            tr = a + c
            if det < 0.0:
                neg += 1
            elif tr < 0.0:
                neg += 2
            i += 2
        else:
            if float(np.real(d[i, i])) < 0.0:
                neg += 1
            i += 1
    return neg


class EigensolverBackend(ABC):
    name: str

    @abstractmethod
    def solve_k(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        ef: float,
        num_band: int,
        *,
        window: Optional[tuple[float, float]] = None,
    ) -> EigenResult:
        raise NotImplementedError

    @abstractmethod
    def count_below(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        shift: float,
    ) -> int:
        raise NotImplementedError


class DenseScipyBackend(EigensolverBackend):
    name = "dense_scipy"

    def solve_k(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        ef: float,
        num_band: int,
        *,
        window: Optional[tuple[float, float]] = None,
    ) -> EigenResult:
        H_d = H_k.toarray() if sp.issparse(H_k) else np.asarray(H_k, dtype=np.complex128)
        S_d = S_k.toarray() if sp.issparse(S_k) else np.asarray(S_k, dtype=np.complex128)
        H_d = 0.5 * (H_d + H_d.conj().T)
        S_d = 0.5 * (S_d + S_d.conj().T)
        evals, evecs = la.eigh(H_d, S_d)
        n = len(evals)
        if num_band < n:
            if window is not None:
                w_lo, w_hi = float(window[0]), float(window[1])
                in_win = np.where((evals >= w_lo) & (evals <= w_hi))[0]
                center = 0.5 * (w_lo + w_hi)
                if len(in_win) <= num_band:
                    in_set = set(in_win.tolist())
                    rem = np.array([i for i in range(n) if i not in in_set], dtype=int)
                    need = num_band - len(in_win)
                    extra = rem[np.argsort(np.abs(evals[rem] - center))[:need]] if (need > 0 and len(rem) > 0) else np.array([], dtype=int)
                    order = np.sort(np.concatenate([in_win, extra]))
                else:
                    order = np.sort(np.argsort(np.abs(evals - center))[:num_band])
            else:
                order = np.sort(np.argsort(np.abs(evals - ef))[:num_band])
            band_offset = int(order[0])
            evals = evals[order]
            evecs = evecs[:, order]
            is_full = False
        else:
            band_offset = 0
            is_full = True
        return EigenResult(
            energies=np.asarray(evals, dtype=np.float64),
            vectors=np.asarray(evecs, dtype=np.complex128),
            is_full_spectrum=is_full,
            solver_name=self.name,
            band_offset=band_offset,
        )

    def count_below(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        shift: float,
    ) -> int:
        H_d = H_k.toarray() if sp.issparse(H_k) else np.asarray(H_k, dtype=np.complex128)
        S_d = S_k.toarray() if sp.issparse(S_k) else np.asarray(S_k, dtype=np.complex128)
        return ldl_inertia_below(H_d, S_d, shift)


class SparseShiftInvertBackend(EigensolverBackend):
    name = "sparse_shift_invert"

    def __init__(self, dense_threshold: int = 512) -> None:
        self.dense_threshold = int(dense_threshold)
        self._dense = DenseScipyBackend()

    def _shift_invert_solve(
        self,
        H_csc: sp.csc_matrix,
        S_csc: sp.csc_matrix,
        sigma: float,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray, Optional[int]]:
        n = H_csc.shape[0]
        if k >= n - 1 or n <= max(6, min(self.dense_threshold, k + 2)):
            res = self._dense.solve_k(H_csc, S_csc, sigma, k)
            return res.energies, res.vectors, res.band_offset

        shift = float(sigma)
        lu = None
        for nudge in (0.0, 1e-7, -1.3e-7, 1e-5):
            try:
                A = (H_csc - (shift + nudge) * S_csc).tocsc().astype(np.complex128)
                lu = spla.splu(A)
                shift = shift + nudge
                break
            except RuntimeError:
                continue
        if lu is None:
            raise AWError(ERR_RUNTIME, f"Sparse LU factorization failed near sigma={sigma}")

        op_inv = spla.LinearOperator((n, n), matvec=lu.solve, dtype=np.complex128)
        evals, evecs = spla.eigsh(H_csc, k=k, M=S_csc, sigma=shift, OPinv=op_inv, which="LM")
        order = np.argsort(np.real(evals))
        evals = np.real(evals[order]).astype(np.float64)
        evecs = np.asarray(evecs[:, order], dtype=np.complex128)
        # Re-orthogonalize in S-metric for numerical precision
        gram = evecs.conj().T @ (S_csc @ evecs)
        gram = 0.5 * (gram + gram.conj().T)
        g_vals, g_vecs = la.eigh(gram)
        g_vals = np.maximum(g_vals, 1e-14)
        evecs = evecs @ (g_vecs @ np.diag(1.0 / np.sqrt(g_vals)) @ g_vecs.conj().T)
        return evals, evecs, None

    @staticmethod
    def _extremal_bound(
        H_csc: sp.csc_matrix,
        S_csc: sp.csc_matrix,
        which: str,
        s_inv: Optional[spla.LinearOperator] = None,
    ) -> tuple[float, spla.LinearOperator]:
        n = H_csc.shape[0]
        if s_inv is None:
            lu_s = spla.splu(S_csc.tocsc().astype(np.complex128))
            s_inv = spla.LinearOperator((n, n), matvec=lu_s.solve, dtype=np.complex128)
        val = spla.eigsh(H_csc, k=1, M=S_csc, Minv=s_inv, which=which, return_eigenvectors=False)[0]
        return float(np.real(val)), s_inv

    def solve_k(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        ef: float,
        num_band: int,
        *,
        window: Optional[tuple[float, float]] = None,
    ) -> EigenResult:
        H_csc = (H_k.tocsc() if sp.issparse(H_k) else sp.csc_matrix(H_k)).astype(np.complex128)
        S_csc = (S_k.tocsc() if sp.issparse(S_k) else sp.csc_matrix(S_k)).astype(np.complex128)
        H_csc = 0.5 * (H_csc + H_csc.getH())
        S_csc = 0.5 * (S_csc + S_csc.getH())
        n = H_csc.shape[0]
        nb_max = min(num_band, n)

        if window is None:
            evals, evecs, offset = self._shift_invert_solve(H_csc, S_csc, ef, nb_max)
            return EigenResult(
                energies=evals,
                vectors=evecs,
                is_full_spectrum=(len(evals) == n),
                solver_name=self.name,
                band_offset=offset,
            )

        w_lo, w_hi = float(window[0]), float(window[1])
        sigma = 0.5 * (w_lo + w_hi) if abs(0.5 * (w_lo + w_hi) - ef) > 0.5 else float(ef)
        nb = min(max(8, min(32, nb_max)), nb_max)
        e_min: Optional[float] = None
        e_max: Optional[float] = None
        s_inv: Optional[spla.LinearOperator] = None
        while True:
            evals, evecs, offset = self._shift_invert_solve(H_csc, S_csc, sigma, nb)
            lo_ok = len(evals) == n or float(evals[0]) < w_lo
            if not lo_ok:
                if e_min is None:
                    e_min, s_inv = self._extremal_bound(H_csc, S_csc, "SA", s_inv)
                lo_ok = float(evals[0]) <= e_min + 1e-6
            hi_ok = len(evals) == n or float(evals[-1]) > w_hi
            if not hi_ok:
                if e_max is None:
                    e_max, s_inv = self._extremal_bound(H_csc, S_csc, "LA", s_inv)
                hi_ok = float(evals[-1]) >= e_max - 1e-6
            bracketed = lo_ok and hi_ok
            if bracketed or nb >= nb_max:
                if not bracketed and nb >= nb_max:
                    raise AWError(
                        ERR_RUNTIME,
                        f"Sparse shift-invert spectrum [{evals[0]:.4f}, {evals[-1]:.4f}] failed to bracket window [{w_lo:.4f}, {w_hi:.4f}] with num_band={nb_max}",
                        hint="Increase num_band or widen eigensolver budget.",
                    )
                return EigenResult(
                    energies=evals,
                    vectors=evecs,
                    is_full_spectrum=(len(evals) == n),
                    solver_name=self.name,
                    band_offset=offset,
                )
            nb = min(2 * nb, nb_max)

    def count_below(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        shift: float,
    ) -> int:
        n = H_k.shape[0]
        if n <= self.dense_threshold:
            return self._dense.count_below(H_k, S_k, shift)
        raise AWError(
            ERR_INERTIA_UNAVAILABLE,
            f"Sylvester inertia is unavailable in SparseShiftInvertBackend for n={n} > dense_threshold={self.dense_threshold} (scipy.sparse.linalg.splu does not expose LDL^T pivot inertia)",
            hint="Use --target window:a,b or halfwidth:x, or switch to external_subprocess (PETSc/SLEPc) or dense_scipy.",
        )


class ExternalSubprocessBackend(EigensolverBackend):
    """Subprocess solver compatible with `workflow/petsc_slepc_solver.py` file protocol."""

    name = "external_subprocess"

    def __init__(
        self,
        command: Optional[list[str] | str] = None,
        *,
        use_hdf5: Optional[bool] = None,
        runner: Optional[Callable[..., Any]] = None,
        dense_threshold: int = 512,
    ) -> None:
        if command is None:
            env_cmd = os.environ.get("AW_PETSC_SOLVER", "").strip()
            if not env_cmd:
                raise AWError(
                    ERR_BACKEND_UNAVAILABLE,
                    "eigensolver_backend='external_subprocess' requires AW_PETSC_SOLVER or explicit command",
                )
            self.command = env_cmd.split()
        elif isinstance(command, str):
            self.command = [command]
        else:
            self.command = list(command)
        self.use_hdf5 = HAS_H5PY if use_hdf5 is None else bool(use_hdf5)
        self.runner = runner or (lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True))
        self.dense_threshold = dense_threshold
        self._dense = DenseScipyBackend()

    def solve_k(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        ef: float,
        num_band: int,
        *,
        window: Optional[tuple[float, float]] = None,
    ) -> EigenResult:
        H_csc = H_k.tocsc() if sp.issparse(H_k) else sp.csc_matrix(H_k, dtype=np.complex128)
        S_csc = S_k.tocsc() if sp.issparse(S_k) else sp.csc_matrix(S_k, dtype=np.complex128)
        H_csr = (0.5 * (H_csc + H_csc.getH())).tocsr()
        S_csr = (0.5 * (S_csc + S_csc.getH())).tocsr()
        n = H_csr.shape[0]
        nb = min(num_band, n)
        ext = ".h5" if (self.use_hdf5 and HAS_H5PY and h5py is not None) else ".npz"
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / f"input{ext}"
            out_path = Path(tmp) / f"output{ext}"
            if ext == ".h5":
                with h5py.File(in_path, "w") as f:
                    f.create_dataset("H_indptr", data=H_csr.indptr)
                    f.create_dataset("H_indices", data=H_csr.indices)
                    f.create_dataset("H_data", data=H_csr.data)
                    f.create_dataset("S_indptr", data=S_csr.indptr)
                    f.create_dataset("S_indices", data=S_csr.indices)
                    f.create_dataset("S_data", data=S_csr.data)
                    f.create_dataset("n", data=np.int64(n))
                    f.create_dataset("ef", data=np.float64(ef))
                    f.create_dataset("nb", data=np.int64(nb))
            else:
                np.savez(
                    in_path,
                    H_indptr=H_csr.indptr,
                    H_indices=H_csr.indices,
                    H_data=H_csr.data,
                    S_indptr=S_csr.indptr,
                    S_indices=S_csr.indices,
                    S_data=S_csr.data,
                    n=np.int64(n),
                    ef=np.float64(ef),
                    nb=np.int64(nb),
                )
            try:
                self.runner([*self.command, str(in_path), str(out_path)])
            except Exception as exc:
                raise AWError(ERR_BACKEND_UNAVAILABLE, f"External eigensolver failed: {exc}") from exc
            if not out_path.is_file():
                raise AWError(ERR_RUNTIME, f"External eigensolver did not create {out_path.name}")
            if ext == ".h5":
                with h5py.File(out_path, "r") as f:
                    evals = np.asarray(f["energy"][()], dtype=np.float64)
                    evecs = np.asarray(f["vectors"][()], dtype=np.complex128)
            else:
                with np.load(out_path) as d:
                    evals = np.asarray(d["energy"], dtype=np.float64)
                    evecs = np.asarray(d["vectors"], dtype=np.complex128)

        order = np.argsort(evals)
        return EigenResult(
            energies=evals[order],
            vectors=evecs[:, order],
            is_full_spectrum=(len(evals) == n),
            solver_name=self.name,
        )

    def count_below(
        self,
        H_k: np.ndarray | sp.spmatrix,
        S_k: np.ndarray | sp.spmatrix,
        shift: float,
    ) -> int:
        n = H_k.shape[0]
        if n <= self.dense_threshold:
            return self._dense.count_below(H_k, S_k, shift)
        raise AWError(
            ERR_INERTIA_UNAVAILABLE,
            f"ExternalSubprocessBackend does not expose inertia for n={n} > dense_threshold={self.dense_threshold}",
        )


def resolve_backend(
    backend_name: str,
    n_ao: int,
    *,
    dense_threshold: int = 512,
    external_cmd: Optional[list[str] | str] = None,
) -> EigensolverBackend:
    req = backend_name.strip().lower()
    aliases = {
        "auto": "auto",
        "dense_scipy": "dense_scipy",
        "dense_interior": "dense_scipy",
        "dense": "dense_scipy",
        "sparse_shift_invert": "sparse_shift_invert",
        "sparse_interior": "sparse_shift_invert",
        "external_subprocess": "external_subprocess",
        "petsc_slepc": "external_subprocess",
    }
    if req not in aliases:
        raise AWError(
            ERR_USAGE,
            f"Unsupported eigensolver backend '{backend_name}'; choose auto, dense_scipy, sparse_shift_invert, or external_subprocess",
        )
    resolved = aliases[req]
    if resolved == "auto":
        resolved = "dense_scipy" if n_ao <= dense_threshold else "sparse_shift_invert"
    if resolved == "dense_scipy":
        return DenseScipyBackend()
    if resolved == "sparse_shift_invert":
        return SparseShiftInvertBackend(dense_threshold=dense_threshold)
    return ExternalSubprocessBackend(command=external_cmd, dense_threshold=dense_threshold)
