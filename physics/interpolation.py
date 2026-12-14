"""Shared Bloch interpolation, Cartesian k-derivatives, degenerate-subspace covariant D_alpha, Berry curvature, effective mass, and topology primitives."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.linalg as la

from .constants import HBAR2_OVER_M0
from .ir import AWError, ERR_INPUT_INVALID, SpinMode
from .model import WannierModel


class WannierInterpolator:
    """Unified batched Bloch interpolator supporting both S=I Wannier and S(k)!=I non-orthogonal AO models."""

    def __init__(self, model: WannierModel) -> None:
        self.model = model
        self.nw = model.num_wann
        self.R = model.R
        self.deg = model.deg
        self.R_cart = model.R @ model.lattice_rows  # (nr, 3) in Angstrom

    def _phases(self, k_fracs: np.ndarray) -> np.ndarray:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        return np.exp(2j * np.pi * (kfs @ self.R.T)) / self.deg[None, :]

    def bloch_eval(
        self,
        blocks_R: np.ndarray,
        k_fracs: np.ndarray,
        *,
        R: Optional[np.ndarray] = None,
        deg: Optional[np.ndarray] = None,
        hermitize: bool = True,
        chunk: int = 1024,
    ) -> np.ndarray:
        """Evaluate O(k) = sum_R exp(+2pi i k.R) / deg(R) * O(R) for arbitrary tensor blocks (nr, ..., nw, nw)."""
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        r_use = self.R if R is None else np.asarray(R, dtype=np.int64)
        d_use = self.deg if deg is None else np.asarray(deg, dtype=np.float64)
        out_shape = (nk,) + blocks_R.shape[1:]
        out = np.empty(out_shape, dtype=np.complex128)
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            ph = np.exp(2j * np.pi * (kf @ r_use.T)) / d_use[None, :]
            ok = np.tensordot(ph, blocks_R, axes=([1], [0]))
            if hermitize:
                ok = 0.5 * (ok + np.swapaxes(ok.conj(), -1, -2))
            out[s : s + chunk] = ok
        return out

    def bloch_H(self, k_fracs: np.ndarray, *, chunk: int = 1024) -> np.ndarray:
        return self.bloch_eval(self.model.H_R, k_fracs, hermitize=True, chunk=chunk)

    def bloch_S(self, k_fracs: np.ndarray, *, chunk: int = 1024) -> np.ndarray:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        if self.model.S_R is None:
            eye = np.eye(self.nw, dtype=np.complex128)
            return np.broadcast_to(eye, (len(kfs), self.nw, self.nw)).copy()
        return self.bloch_eval(self.model.S_R, kfs, hermitize=True, chunk=chunk)

    def bloch_dH(self, k_fracs: np.ndarray, alpha: int, *, chunk: int = 1024) -> np.ndarray:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        out = np.empty((nk, self.nw, self.nw), dtype=np.complex128)
        factor = (1j * self.R_cart[:, alpha]) / self.deg
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            ph = np.exp(2j * np.pi * (kf @ self.R.T)) * factor[None, :]
            dk = np.tensordot(ph, self.model.H_R, axes=([1], [0]))
            out[s : s + chunk] = 0.5 * (dk + np.swapaxes(dk.conj(), -1, -2))
        return out

    def bloch_dS(self, k_fracs: np.ndarray, alpha: int, *, chunk: int = 1024) -> np.ndarray:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        if self.model.S_R is None:
            return np.zeros((nk, self.nw, self.nw), dtype=np.complex128)
        out = np.empty((nk, self.nw, self.nw), dtype=np.complex128)
        factor = (1j * self.R_cart[:, alpha]) / self.deg
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            ph = np.exp(2j * np.pi * (kf @ self.R.T)) * factor[None, :]
            dk = np.tensordot(ph, self.model.S_R, axes=([1], [0]))
            out[s : s + chunk] = 0.5 * (dk + np.swapaxes(dk.conj(), -1, -2))
        return out

    def bloch_d2H(self, k_fracs: np.ndarray, alpha: int, beta: int, *, chunk: int = 1024) -> np.ndarray:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        out = np.empty((nk, self.nw, self.nw), dtype=np.complex128)
        factor = (-self.R_cart[:, alpha] * self.R_cart[:, beta]) / self.deg
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            ph = np.exp(2j * np.pi * (kf @ self.R.T)) * factor[None, :]
            dk = np.tensordot(ph, self.model.H_R, axes=([1], [0]))
            out[s : s + chunk] = 0.5 * (dk + np.swapaxes(dk.conj(), -1, -2))
        return out

    def bloch_AW(self, k_fracs: np.ndarray, alpha: int, *, chunk: int = 1024) -> np.ndarray:
        if self.model.r_R is None:
            raise AWError(ERR_INPUT_INVALID, "Model has no position operator r_R")
        return self.bloch_eval(self.model.r_R[:, alpha], k_fracs, hermitize=True, chunk=chunk)

    def bloch_dAW(self, k_fracs: np.ndarray, alpha: int, beta: int, *, chunk: int = 1024) -> np.ndarray:
        """Compute d/dk_alpha A^W_beta(k), Hermitianized symmetrically for A^W_beta = 0.5*(r_beta + r_beta^H)."""
        if self.model.r_R is None:
            raise AWError(ERR_INPUT_INVALID, "Model has no position operator r_R")
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        out = np.empty((nk, self.nw, self.nw), dtype=np.complex128)
        factor = (1j * self.R_cart[:, alpha]) / self.deg
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            ph = np.exp(2j * np.pi * (kf @ self.R.T)) * factor[None, :]
            dk = np.tensordot(ph, self.model.r_R[:, beta], axes=([1], [0]))
            out[s : s + chunk] = 0.5 * (dk + np.swapaxes(dk.conj(), -1, -2))
        return out

    def bloch_r_raw(self, k_fracs: np.ndarray, alpha: int, *, chunk: int = 1024) -> np.ndarray:
        """Evaluate un-Hermitized position matrix r_alpha(k) = sum_R e^{ik.R}/deg(R) <0|r_alpha|R>.

        Preserves the exact non-orthogonal identity r_alpha(k) - r_alpha(k)^H = -i dS/dk_alpha when S(k) != I.
        """
        if self.model.r_R is None:
            raise AWError(ERR_INPUT_INVALID, "Model has no position operator r_R")
        return self.bloch_eval(self.model.r_R[:, alpha], k_fracs, hermitize=False, chunk=chunk)

    def bloch_dr_raw(self, k_fracs: np.ndarray, alpha: int, beta: int, *, chunk: int = 1024) -> np.ndarray:
        """Evaluate un-Hermitized Cartesian derivative d/dk_alpha r_beta(k) = sum_R i R_alpha e^{ik.R}/deg(R) r_beta(R)."""
        if self.model.r_R is None:
            raise AWError(ERR_INPUT_INVALID, "Model has no position operator r_R")
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        out = np.empty((nk, self.nw, self.nw), dtype=np.complex128)
        factor = (1j * self.R_cart[:, alpha]) / self.deg
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            ph = np.exp(2j * np.pi * (kf @ self.R.T)) * factor[None, :]
            out[s : s + chunk] = np.tensordot(ph, self.model.r_R[:, beta], axes=([1], [0]))
        return out

    @staticmethod
    def _voigt_quad_index(alpha: int, beta: int) -> int:
        a, b = (int(alpha), int(beta)) if alpha <= beta else (int(beta), int(alpha))
        return {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}[(a, b)]

    def bloch_Q(self, k_fracs: np.ndarray, alpha: int, beta: int, *, chunk: int = 1024) -> np.ndarray:
        """Evaluate un-Hermitized continuum quadrupole matrix Q_{alpha,beta}(k) = sum_R e^{ik.R}/deg(R) <0|r_a r_b|R>."""
        if self.model.quadrupole_R is None:
            raise AWError(ERR_INPUT_INVALID, "Model has no quadrupole operator quadrupole_R")
        q_idx = self._voigt_quad_index(alpha, beta)
        return self.bloch_eval(self.model.quadrupole_R[:, q_idx], k_fracs, hermitize=False, chunk=chunk)

    def bloch_spin(self, k_fracs: np.ndarray, *, chunk: int = 1024) -> np.ndarray:
        if self.model.spin_R is None:
            raise AWError(ERR_INPUT_INVALID, "Model has no spin operator spin_R")
        return self.bloch_eval(self.model.spin_R, k_fracs, hermitize=True, chunk=chunk)

    def solve_k(
        self,
        k_fracs: np.ndarray,
        *,
        return_vectors: bool = True,
        chunk: int = 1024,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Solve H(k) C(k) = S(k) C(k) E(k) with C^H S C = I."""
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        evals = np.empty((nk, self.nw), dtype=np.float64)
        evecs = np.empty((nk, self.nw, self.nw), dtype=np.complex128) if return_vectors else None
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            Hk = self.bloch_H(kf, chunk=chunk)
            if self.model.S_R is None:
                if return_vectors:
                    e, v = np.linalg.eigh(Hk)
                    evals[s : s + chunk] = e
                    assert evecs is not None
                    evecs[s : s + chunk] = v
                else:
                    evals[s : s + chunk] = np.linalg.eigvalsh(Hk)
            else:
                Sk = self.bloch_S(kf, chunk=chunk)
                for i in range(len(kf)):
                    if return_vectors:
                        e, v = la.eigh(Hk[i], Sk[i])
                        evals[s + i] = e
                        assert evecs is not None
                        evecs[s + i] = v
                    else:
                        evals[s + i] = la.eigvalsh(Hk[i], Sk[i])
        if return_vectors:
            assert evecs is not None
            return evals, evecs
        return evals

    def eval_E_vel_batch(self, k_fracs: np.ndarray, *, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Compute band energies E(k) [eV] and Cartesian velocities v(k) = dE/dk [eV*A]."""
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        nk = len(kfs)
        E_out = np.empty((nk, self.nw), dtype=np.float64)
        vel_out = np.empty((nk, self.nw, 3), dtype=np.float64)
        for s in range(0, nk, chunk):
            kf = kfs[s : s + chunk]
            E, C = self.solve_k(kf, return_vectors=True, chunk=chunk)
            E_out[s : s + chunk] = E
            for alpha in range(3):
                dHa = self.bloch_dH(kf, alpha, chunk=chunk)
                tmp_h = np.einsum("kij,kjn->kin", dHa, C)
                v_a = np.real(np.einsum("kin,kin->kn", C.conj(), tmp_h))
                if self.model.S_R is not None:
                    dSa = self.bloch_dS(kf, alpha, chunk=chunk)
                    tmp_s = np.einsum("kij,kjn->kin", dSa, C)
                    s_term = np.real(np.einsum("kin,kin->kn", C.conj(), tmp_s))
                    v_a = v_a - E * s_term
                vel_out[s : s + chunk, :, alpha] = v_a
        return E_out, vel_out

    @staticmethod
    def cluster_degenerate_bands(E_k: np.ndarray, deg_tol: float = 1e-5) -> np.ndarray:
        """Partition sorted eigenvalues into degenerate cluster IDs where gap <= deg_tol."""
        E = np.asarray(E_k, dtype=np.float64)
        clusters = np.zeros(len(E), dtype=int)
        cid = 0
        for i in range(1, len(E)):
            if abs(E[i] - E[i - 1]) > deg_tol:
                cid += 1
            clusters[i] = cid
        return clusters

    @classmethod
    def compute_D_tilde(
        cls,
        E_k: np.ndarray,
        C_k: np.ndarray,
        dH_k: np.ndarray,
        dS_k: Optional[np.ndarray] = None,
        *,
        deg_tol: float = 1e-5,
        eta: float = 0.0,
    ) -> np.ndarray:
        """Anti-Hermitianized covariant derivative matrix D_tilde_mn = (Hbar_mn - 0.5*(Em+En)*Sbar_mn)/(En-Em).

        Zeroed inside degenerate clusters (|Em - En| <= deg_tol).
        """
        E = np.asarray(E_k, dtype=np.float64)
        C = np.asarray(C_k, dtype=np.complex128)
        Hbar = C.conj().T @ dH_k @ C
        if dS_k is not None:
            Sbar = C.conj().T @ dS_k @ C
            E_avg = 0.5 * (E[:, None] + E[None, :])
            num = Hbar - E_avg * Sbar
        else:
            num = Hbar

        clusters = cls.cluster_degenerate_bands(E, deg_tol=deg_tol)
        diff_cluster = clusters[:, None] != clusters[None, :]
        dE = E[None, :] - E[:, None]  # dE[m, n] = E_n - E_m
        D = np.zeros_like(num, dtype=np.complex128)
        if eta > 0.0:
            denom = dE * dE + eta * eta
            mask = diff_cluster & (denom > 0.0)
            D[mask] = num[mask] * dE[mask] / denom[mask]
        else:
            mask = diff_cluster & (np.abs(dE) > 0.0)
            D[mask] = num[mask] / dE[mask]
        # Exact anti-Hermiticity cleanup
        return 0.5 * (D - D.conj().T)

    @classmethod
    def compute_D_cov(
        cls,
        E_k: np.ndarray,
        C_k: np.ndarray,
        dH_k: np.ndarray,
        dS_k: Optional[np.ndarray] = None,
        *,
        occ_idx: Optional[np.ndarray] = None,
        deg_tol: float = 1e-5,
        eta: float = 0.0,
    ) -> np.ndarray:
        """Exact non-orthogonal covariant derivative matrix D_cov = C^H S (dC/dk).

        Between distinct energy clusters: D_cov[m, n] = (Hbar[m, n] - E_n * Sbar[m, n]) / (E_n - E_m).
        Inside degenerate clusters (and inside isolated occ_idx manifold when provided):
        D_cov[m, n] = -0.5 * Sbar[m, n], satisfying D_cov + D_cov^H == -Sbar everywhere.
        """
        E = np.asarray(E_k, dtype=np.float64)
        C = np.asarray(C_k, dtype=np.complex128)
        n = len(E)
        Hbar = C.conj().T @ dH_k @ C
        Sbar = (C.conj().T @ dS_k @ C) if dS_k is not None else np.zeros((n, n), dtype=np.complex128)
        clusters = cls.cluster_degenerate_bands(E, deg_tol=deg_tol)
        diff_cluster = clusters[:, None] != clusters[None, :]
        dE = E[None, :] - E[:, None]
        num = Hbar - Sbar * E[None, :]
        Dcov = np.zeros((n, n), dtype=np.complex128)
        if eta > 0.0:
            denom = dE * dE + eta * eta
            mask = diff_cluster & (denom > 0.0)
            Dcov[mask] = num[mask] * dE[mask] / denom[mask]
        else:
            mask = diff_cluster & (np.abs(dE) > 0.0)
            Dcov[mask] = num[mask] / dE[mask]
        same_cluster = ~diff_cluster
        if dS_k is not None:
            Dcov[same_cluster] = -0.5 * Sbar[same_cluster]
        if occ_idx is not None and len(occ_idx) > 0:
            Dcov[np.ix_(occ_idx, occ_idx)] = -0.5 * Sbar[np.ix_(occ_idx, occ_idx)]
        return Dcov

    def berry_curvature(
        self,
        k_frac: np.ndarray,
        n_occ: int | np.ndarray,
        *,
        alpha: int = 0,
        beta: int = 1,
        deg_tol: float = 1e-5,
        eta: float = 0.0,
    ) -> dict[str, Any]:
        """Compute 4-term WYSV06 Berry curvature Omega_{alpha,beta}(k) [Angstrom^2].

        Returns breakdown {omega_total, omega_bar, omega_da_ad, omega_dd, omega_aa,
        position_operator_mode, operator_quality}.
        """
        kf = np.asarray(k_frac, dtype=np.float64).reshape(1, 3)
        E_arr, C_arr = self.solve_k(kf, return_vectors=True)
        E = E_arr[0]
        C = C_arr[0]
        nw = self.nw

        if isinstance(n_occ, (int, np.integer)):
            occ_idx = np.arange(0, int(n_occ), dtype=int)
            unocc_idx = np.arange(int(n_occ), nw, dtype=int)
            occ_weights = None
        else:
            occ_weights = np.asarray(n_occ, dtype=np.float64).ravel()
            if len(occ_weights) != nw:
                raise AWError(ERR_INPUT_INVALID, f"Occupation weights length {len(occ_weights)} != {nw}")
            occ_idx = np.where(occ_weights > 1e-12)[0]
            unocc_idx = np.where(occ_weights < 1.0 - 1e-12)[0]

        dHa = self.bloch_dH(kf, alpha)[0]
        dHb = self.bloch_dH(kf, beta)[0]
        dSa = self.bloch_dS(kf, alpha)[0] if self.model.S_R is not None else None
        dSb = self.bloch_dS(kf, beta)[0] if self.model.S_R is not None else None

        Da = self.compute_D_tilde(E, C, dHa, dSa, deg_tol=deg_tol, eta=eta)
        Db = self.compute_D_tilde(E, C, dHb, dSb, deg_tol=deg_tol, eta=eta)

        if occ_weights is None:
            if len(occ_idx) == 0 or len(unocc_idx) == 0:
                om_dd = 0.0
            else:
                om_dd = float(
                    2.0 * np.imag(np.sum(Da[np.ix_(occ_idx, unocc_idx)] * Db[np.ix_(unocc_idx, occ_idx)].T))
                )
        else:
            # General partial occupation: sum_{n,m} f_n (1 - f_m) ... = sum_{n,m} (f_n - f_m)/2 * 2 Im(D_a[n,m] D_b[m,n])
            f_diff = occ_weights[:, None] * (1.0 - occ_weights[None, :])
            om_dd = float(2.0 * np.imag(np.sum(f_diff * (Da * Db.T))))

        pos_mode = self.model.position_operator_mode
        if self.model.r_R is None or pos_mode == "missing":
            return {
                "omega_total": om_dd,
                "omega_bar": None,
                "omega_da_ad": None,
                "omega_dd": om_dd,
                "omega_aa": None,
                "position_operator_mode": "missing",
                "operator_quality": "missing_operators",
            }

        if self.model.S_R is not None:
            # Exact non-orthogonal continuum AO Berry curvature (HopTB / Lee-Wang-Yates-Vanderbilt).
            # Preserves r(k) - r(k)^H = -i dS/dk without artificial Hermitization and includes
            # the full non-orthogonal covariant derivative D_cov = C^H S dC/dk (with -0.5 Sbar).
            r_a = self.bloch_r_raw(kf, alpha)[0]
            r_b = self.bloch_r_raw(kf, beta)[0]
            dr_ab = self.bloch_dr_raw(kf, alpha, beta)[0]
            dr_ba = self.bloch_dr_raw(kf, beta, alpha)[0]
            rbar_a = C.conj().T @ r_a @ C
            rbar_b = C.conj().T @ r_b @ C
            Ombar = C.conj().T @ (dr_ab - dr_ba) @ C
            Dcov_a = self.compute_D_cov(E, C, dHa, dSa, occ_idx=(occ_idx if occ_weights is None else None), deg_tol=deg_tol, eta=eta)
            Dcov_b = self.compute_D_cov(E, C, dHb, dSb, occ_idx=(occ_idx if occ_weights is None else None), deg_tol=deg_tol, eta=eta)
            M_dd = -1j * (Dcov_a @ Dcov_b - Dcov_b @ Dcov_a)
            M_da = Dcov_a.conj().T @ rbar_b + rbar_b @ Dcov_a - Dcov_b.conj().T @ rbar_a - rbar_a @ Dcov_b
            if occ_weights is None:
                om_bar = float(np.real(np.trace(Ombar[np.ix_(occ_idx, occ_idx)]))) if len(occ_idx) else 0.0
                om_dd_full = float(np.real(np.trace(M_dd[np.ix_(occ_idx, occ_idx)]))) if len(occ_idx) else 0.0
                om_da_ad = float(np.real(np.trace(M_da[np.ix_(occ_idx, occ_idx)]))) if len(occ_idx) else 0.0
                om_aa = 0.0
                if len(occ_idx) and len(unocc_idx):
                    A_a_ou = 0.5 * (rbar_a + rbar_a.conj().T)[np.ix_(occ_idx, unocc_idx)]
                    A_b_uo = 0.5 * (rbar_b + rbar_b.conj().T)[np.ix_(unocc_idx, occ_idx)]
                    om_aa = float(-2.0 * np.imag(np.sum(A_a_ou * A_b_uo.T)))
            else:
                om_bar = float(np.real(np.sum(occ_weights * np.diag(Ombar))))
                om_dd_full = float(np.real(np.sum(occ_weights * np.diag(M_dd))))
                om_da_ad = float(np.real(np.sum(occ_weights * np.diag(M_da))))
                f_diff = occ_weights[:, None] * (1.0 - occ_weights[None, :])
                Ah_a = 0.5 * (rbar_a + rbar_a.conj().T)
                Ah_b = 0.5 * (rbar_b + rbar_b.conj().T)
                om_aa = float(-2.0 * np.imag(np.sum(f_diff * (Ah_a * Ah_b.T))))
            om_total = float(om_bar + om_da_ad + om_dd_full)
            op_qual = "computed" if pos_mode in ("exact_continuum_ao", "tight_binding_diagonal_or_tb_only") else "approximate"
            return {
                "omega_total": om_total,
                "omega_bar": om_bar,
                "omega_da_ad": om_da_ad,
                "omega_dd": om_dd_full,
                "omega_aa": om_aa,
                "position_operator_mode": pos_mode,
                "operator_quality": op_qual,
            }

        AW_a = self.bloch_AW(kf, alpha)[0]
        AW_b = self.bloch_AW(kf, beta)[0]
        Abar_a = 0.5 * (C.conj().T @ AW_a @ C + (C.conj().T @ AW_a @ C).conj().T)
        Abar_b = 0.5 * (C.conj().T @ AW_b @ C + (C.conj().T @ AW_b @ C).conj().T)

        dAW_ab = self.bloch_dAW(kf, alpha, beta)[0]
        dAW_ba = self.bloch_dAW(kf, beta, alpha)[0]
        OmW = 0.5 * ((dAW_ab - dAW_ba) + (dAW_ab - dAW_ba).conj().T)
        Ombar = C.conj().T @ OmW @ C

        if occ_weights is None:
            om_bar = float(np.real(np.trace(Ombar[np.ix_(occ_idx, occ_idx)]))) if len(occ_idx) else 0.0
            if len(occ_idx) == 0 or len(unocc_idx) == 0:
                om_da_ad = 0.0
                om_aa = 0.0
            else:
                A_a_ou = Abar_a[np.ix_(occ_idx, unocc_idx)]
                A_b_uo = Abar_b[np.ix_(unocc_idx, occ_idx)]
                D_a_ou = Da[np.ix_(occ_idx, unocc_idx)]
                D_b_uo = Db[np.ix_(unocc_idx, occ_idx)]
                om_da_ad = float(-2.0 * np.real(np.sum(A_a_ou * D_b_uo.T + D_a_ou * A_b_uo.T)))
                om_aa = float(-2.0 * np.imag(np.sum(A_a_ou * A_b_uo.T)))
        else:
            om_bar = float(np.real(np.sum(occ_weights * np.diag(Ombar))))
            f_diff = occ_weights[:, None] * (1.0 - occ_weights[None, :])
            om_da_ad = float(-2.0 * np.real(np.sum(f_diff * (Abar_a * Db.T + Da * Abar_b.T))))
            om_aa = float(-2.0 * np.imag(np.sum(f_diff * (Abar_a * Abar_b.T))))

        if pos_mode == "tight_binding_diagonal_or_tb_only":
            om_total = float(om_bar + om_da_ad + om_dd + om_aa)
            op_qual = "computed"
        elif pos_mode == "exact_continuum_ao":
            om_total = float(om_bar + om_da_ad + om_dd)
            op_qual = "computed"
        else:  # finite_diff_fallback
            om_total = float(om_bar + om_da_ad + om_dd)
            op_qual = "approximate"

        return {
            "omega_total": om_total,
            "omega_bar": om_bar,
            "omega_da_ad": om_da_ad,
            "omega_dd": om_dd,
            "omega_aa": om_aa,
            "position_operator_mode": pos_mode,
            "operator_quality": op_qual,
        }

    def berry_curvature_vector(
        self,
        k_frac: np.ndarray,
        n_occ: int | np.ndarray,
        *,
        deg_tol: float = 1e-5,
        eta: float = 0.0,
    ) -> dict[str, Any]:
        """Return 3D Berry curvature pseudovector (Omega_x=Omega_yz, Omega_y=Omega_zx, Omega_z=Omega_xy)."""
        bx = self.berry_curvature(k_frac, n_occ, alpha=1, beta=2, deg_tol=deg_tol, eta=eta)
        by = self.berry_curvature(k_frac, n_occ, alpha=2, beta=0, deg_tol=deg_tol, eta=eta)
        bz = self.berry_curvature(k_frac, n_occ, alpha=0, beta=1, deg_tol=deg_tol, eta=eta)
        return {
            "omega_vec_A2": [bx["omega_total"], by["omega_total"], bz["omega_total"]],
            "omega_dd_vec_A2": [bx["omega_dd"], by["omega_dd"], bz["omega_dd"]],
            "components": {"x_yz": bx, "y_zx": by, "z_xy": bz},
            "position_operator_mode": bz["position_operator_mode"],
            "operator_quality": bz["operator_quality"],
        }

    def effective_mass_tensor(
        self,
        k0_frac: np.ndarray,
        band_idx: int,
        *,
        dims: tuple[int, ...] = (0, 1, 2),
        dk_cart: float = 0.01,
        check_convergence: bool = True,
    ) -> dict[str, Any]:
        """Compute signed effective mass tensor, principal values, eigenvectors, and step convergence."""
        dims_t = tuple(int(d) for d in dims)
        if not dims_t:
            return {
                "m_over_m0": [],
                "principal_curvatures_eV_A2": [],
                "hessian_eV_A2": [],
                "principal_axes_cart": [],
                "dk_cart": float(dk_cart),
                "converged": True,
                "step_rel_diff": 0.0,
            }
        k0 = np.asarray(k0_frac, dtype=np.float64).reshape(3)
        B_inv = np.linalg.inv(self.model.rlat_rows)

        # Reference eigenvector at k0 for branch tracking across small dk when non-degenerate
        e0_all, c0_all = self.solve_k(k0[None, :], return_vectors=True)
        e0_vec = e0_all[0]
        c0_ref = c0_all[0, :, band_idx]
        s0 = self.bloch_S(k0[None, :])[0] if self.model.S_R is not None else None
        is_deg_k0 = bool(
            (band_idx > 0 and abs(e0_vec[band_idx] - e0_vec[band_idx - 1]) < 1e-6)
            or (band_idx + 1 < self.nw and abs(e0_vec[band_idx + 1] - e0_vec[band_idx]) < 1e-6)
        )

        def _energy_at(dk_c: np.ndarray) -> float:
            kf = k0 + dk_c @ B_inv
            if is_deg_k0 or float(np.linalg.norm(dk_c)) < 1e-14:
                return float(self.solve_k(kf[None, :], return_vectors=False)[0, band_idx])
            e_k, c_k = self.solve_k(kf[None, :], return_vectors=True)
            if s0 is not None:
                ov = np.abs(c0_ref.conj() @ (s0 @ c_k[0]))
            else:
                ov = np.abs(c0_ref.conj() @ c_k[0])
            best = int(np.argmax(ov))
            # Only switch from band_idx if overlap strongly favors an adjacent crossing band
            idx_use = best if ov[best] > 0.7 else band_idx
            return float(e_k[0, idx_use])

        def _compute_hess(h: float) -> np.ndarray:
            e0 = _energy_at(np.zeros(3))
            nd = len(dims_t)
            hess = np.zeros((nd, nd), dtype=np.float64)
            for i, a in enumerate(dims_t):
                da = np.zeros(3)
                da[a] = h
                hess[i, i] = (_energy_at(da) - 2.0 * e0 + _energy_at(-da)) / (h * h)
                for j in range(i + 1, nd):
                    b = dims_t[j]
                    db = np.zeros(3)
                    db[b] = h
                    hij = (_energy_at(da + db) - _energy_at(da - db) - _energy_at(-da + db) + _energy_at(-da - db)) / (
                        4.0 * h * h
                    )
                    hess[i, j] = hess[j, i] = hij
            return hess

        hess = _compute_hess(dk_cart)
        curv, vecs = np.linalg.eigh(hess)
        raw_masses = [float(HBAR2_OVER_M0 / c) if abs(c) > 1e-6 else None for c in curv]
        order = sorted(range(len(raw_masses)), key=lambda i: float("inf") if raw_masses[i] is None else abs(raw_masses[i]))
        masses_sorted = [round(raw_masses[i], 6) if raw_masses[i] is not None else None for i in order]
        curv_sorted = [float(curv[i]) for i in order]
        axes_sorted = [[float(vecs[r, i]) for r in range(len(dims_t))] for i in order]

        step_rel_diff = 0.0
        converged = True
        if check_convergence:
            hess_half = _compute_hess(0.5 * dk_cart)
            curv_half = np.linalg.eigvalsh(hess_half)
            masses_half = sorted(
                [float(HBAR2_OVER_M0 / c) if abs(c) > 1e-6 else None for c in curv_half],
                key=lambda x: float("inf") if x is None else abs(x),
            )
            diffs = []
            for m1, m2 in zip(masses_sorted, masses_half):
                if m1 is not None and m2 is not None:
                    diffs.append(abs(m1 - m2) / max(abs(m1), 1e-6))
            step_rel_diff = float(max(diffs)) if diffs else 0.0
            converged = step_rel_diff < 0.02

        return {
            "dims": list(dims_t),
            "m_over_m0": masses_sorted,
            "principal_curvatures_eV_A2": curv_sorted,
            "hessian_eV_A2": hess.tolist(),
            "principal_axes_cart": axes_sorted,
            "dk_cart": float(dk_cart),
            "converged": converged,
            "step_rel_diff": round(step_rel_diff, 6),
        }

    def _link_overlap(
        self,
        C_i: np.ndarray,
        C_j: np.ndarray,
        k_i: np.ndarray,
        k_j_unwrapped: np.ndarray,
    ) -> np.ndarray:
        """Compute link overlap M(k_i, k_j) using S-metric midpoint overlap when S_R != None."""
        if self.model.S_R is None:
            return C_i.conj().T @ C_j
        delta_frac = np.asarray(k_j_unwrapped, dtype=np.float64) - np.asarray(k_i, dtype=np.float64)
        b_vec = self.model.rlat @ delta_frac
        k_mid = np.asarray(k_i, dtype=np.float64) + 0.5 * delta_frac
        ph_mid = np.exp(2j * np.pi * (self.R @ k_mid)) / self.deg
        S_mid = np.tensordot(ph_mid, self.model.S_R, axes=(0, 0))
        S_mid = 0.5 * (S_mid + S_mid.conj().T)
        if self.model.centres_cart is not None:
            phases_ao = np.exp(-1j * (self.model.centres_cart.T @ (0.5 * b_vec)))
            Ci_p = np.conj(phases_ao)[:, None] * C_i
            Cj_p = phases_ao[:, None] * C_j
            return Ci_p.conj().T @ (S_mid @ Cj_p)
        return C_i.conj().T @ (S_mid @ C_j)

    def fhs_chern_2d(
        self,
        nk: int,
        n_occ: int,
        *,
        plane_axes: tuple[int, int] = (0, 1),
        k_perp_frac: float = 0.0,
        check_convergence: bool = True,
    ) -> dict[str, Any]:
        """Fukui-Hatsugai-Suzuki Chern number on an arbitrary periodic 2D plane with -angle sign & convergence check."""
        ax1, ax2 = int(plane_axes[0]), int(plane_axes[1])
        ax_perp = ({0, 1, 2} - {ax1, ax2}).pop()

        def _run_grid(n: int) -> tuple[float, float]:
            u_grid = np.empty((n, n, self.nw, n_occ), dtype=np.complex128)
            k_grid = np.zeros((n, n, 3), dtype=np.float64)
            min_gap = float("inf")
            for ix in range(n):
                kfs = np.zeros((n, 3), dtype=np.float64)
                kfs[:, ax1] = ix / n
                kfs[:, ax2] = np.arange(n) / n
                kfs[:, ax_perp] = k_perp_frac
                k_grid[ix] = kfs
                E_row, V_row = self.solve_k(kfs, return_vectors=True)
                u_grid[ix] = V_row[:, :, :n_occ]
                if 0 < n_occ < self.nw:
                    min_gap = min(min_gap, float(np.min(E_row[:, n_occ] - E_row[:, n_occ - 1])))
            tot = 0.0
            for ix in range(n):
                ix1 = (ix + 1) % n
                dx_step = 1.0 / n
                for iy in range(n):
                    iy1 = (iy + 1) % n
                    dy_step = 1.0 / n
                    k00 = k_grid[ix, iy]
                    k10_unw = k00.copy(); k10_unw[ax1] += dx_step
                    k11_unw = k10_unw.copy(); k11_unw[ax2] += dy_step
                    k01_unw = k00.copy(); k01_unw[ax2] += dy_step

                    U1 = np.linalg.det(self._link_overlap(u_grid[ix, iy], u_grid[ix1, iy], k00, k10_unw))
                    U2 = np.linalg.det(self._link_overlap(u_grid[ix1, iy], u_grid[ix1, iy1], k10_unw, k11_unw))
                    U3 = np.linalg.det(self._link_overlap(u_grid[ix1, iy1], u_grid[ix, iy1], k11_unw, k01_unw))
                    U4 = np.linalg.det(self._link_overlap(u_grid[ix, iy1], u_grid[ix, iy], k01_unw, k00))
                    # Link product exp(-i Omega d^2k) -> -np.angle gives +C = (1/2pi) int Omega
                    tot += float(-np.angle(U1 * U2 * U3 * U4))
            return float(tot / (2.0 * np.pi)), float(min_gap)

        c1, gap1 = _run_grid(nk)
        if not check_convergence:
            return {
                "chern": c1,
                "chern_int": int(round(c1)),
                "min_direct_gap_eV": gap1,
                "nk": nk,
                "converged": abs(round(c1) - c1) < 1e-3 and gap1 > 1e-4,
            }

        nk2 = max(nk + 4, int(np.ceil(1.5 * nk)))
        c2, gap2 = _run_grid(nk2)
        min_gap = min(gap1, gap2)
        quant_err = abs(round(c2) - c2)
        conv = (min_gap > 1e-4) and (abs(c2 - c1) < 1e-3) and (quant_err < 1e-3)
        return {
            "chern": c2,
            "chern_int": int(round(c2)),
            "chern_coarse": c1,
            "nk_coarse": nk,
            "nk_fine": nk2,
            "min_direct_gap_eV": min_gap,
            "quantization_error": float(quant_err),
            "mesh_diff": float(abs(c2 - c1)),
            "converged": bool(conv),
        }

    def check_trs(self, *, n_samples: int = 32, tol_eV: float = 1e-4) -> dict[str, Any]:
        """Verify time-reversal symmetry E(k) == E(-k) across periodic axes."""
        per_axes = self.model.periodic_axis_indices
        if not per_axes:
            return {"trs_max_diff_eV": 0.0, "trs_ok": True}
        rng = np.random.default_rng(20261211)
        k_pts = np.zeros((n_samples, 3), dtype=np.float64)
        for ax in per_axes:
            k_pts[:, ax] = rng.uniform(0.05, 0.45, size=n_samples)
        ep = self.solve_k(k_pts, return_vectors=False)
        em = self.solve_k(-k_pts, return_vectors=False)
        diff = float(np.max(np.abs(ep - em)))
        return {"trs_max_diff_eV": diff, "trs_ok": bool(diff <= tol_eV)}

    def wilson_loop_z2_2d(
        self,
        nk1: int,
        nk2: int,
        n_occ: int,
        *,
        plane_axes: tuple[int, int] = (0, 1),
        k_perp_frac: float = 0.0,
        require_trs: bool = True,
        trs_tol_eV: float = 1e-4,
        check_convergence: bool = True,
    ) -> dict[str, Any]:
        """Compute 2D Z2 invariant via Yu-Qi-Bernevig-Dai-Fang Wilson loop on arbitrary periodic plane."""
        ax1, ax2 = int(plane_axes[0]), int(plane_axes[1])
        ax_perp = ({0, 1, 2} - {ax1, ax2}).pop()

        trs_info = self.check_trs(tol_eV=trs_tol_eV) if require_trs else {"trs_max_diff_eV": 0.0, "trs_ok": True}
        if require_trs and not trs_info["trs_ok"]:
            return {
                "z2": None,
                "converged": False,
                "trs_ok": False,
                "trs_max_diff_eV": trs_info["trs_max_diff_eV"],
                "min_direct_gap_eV": None,
                "wcc_min_gap": None,
                "reason": f"TRS broken (max |E(k)-E(-k)| = {trs_info['trs_max_diff_eV']:.3e} eV)",
            }

        def _run_wl(n1: int, n2: int) -> tuple[int, float, float, np.ndarray]:
            k2s = np.linspace(0.0, 0.5, n2)
            wcc = np.zeros((n2, n_occ), dtype=np.float64)
            min_gap = float("inf")
            for j, k2 in enumerate(k2s):
                kfs = np.zeros((n1, 3), dtype=np.float64)
                kfs[:, ax1] = np.arange(n1) / n1
                kfs[:, ax2] = k2
                kfs[:, ax_perp] = k_perp_frac
                E_line, V_line = self.solve_k(kfs, return_vectors=True)
                U_occ = V_line[:, :, :n_occ]
                if 0 < n_occ < self.nw:
                    min_gap = min(min_gap, float(np.min(E_line[:, n_occ] - E_line[:, n_occ - 1])))
                W = np.eye(n_occ, dtype=np.complex128)
                for i in range(n1):
                    k_i = kfs[i]
                    k_next_unw = k_i.copy()
                    k_next_unw[ax1] += 1.0 / n1
                    M = self._link_overlap(U_occ[i], U_occ[(i + 1) % n1], k_i, k_next_unw)
                    u, _, vh = np.linalg.svd(M)
                    W = W @ (u @ vh)
                # Map WCC to [-0.5, 0.5)
                phases = np.angle(np.linalg.eigvals(W)) / (2.0 * np.pi)
                wcc[j] = np.sort(((phases + 0.5) % 1.0) - 0.5)

            z2 = 0
            min_largest_gap = float("inf")
            for j in range(n2 - 1):
                th, th2 = wcc[j], wcc[j + 1]
                g1 = np.diff(np.append(th, th[0] + 1.0))
                ig1 = int(np.argmax(g1))
                min_largest_gap = min(min_largest_gap, float(g1[ig1]))
                m1 = th[ig1] + 0.5 * g1[ig1]
                m1 -= 1.0 if m1 >= 0.5 else 0.0

                g2 = np.diff(np.append(th2, th2[0] + 1.0))
                ig2 = int(np.argmax(g2))
                min_largest_gap = min(min_largest_gap, float(g2[ig2]))
                m2 = th2[ig2] + 0.5 * g2[ig2]
                m2 -= 1.0 if m2 >= 0.5 else 0.0

                d = (m2 - m1 + 0.5) % 1.0 - 0.5
                if d > 0:
                    z2 += sum(1 for x in th2 if 0 < ((x - m1) % 1.0) < d)
                else:
                    z2 += sum(1 for x in th2 if 0 < ((m1 - x) % 1.0) < (-d))
            return int(z2 % 2), float(min_gap), float(min_largest_gap), wcc

        z2_1, gap1, wcc_gap1, wcc1 = _run_wl(nk1, nk2)
        if not check_convergence:
            return {
                "z2": z2_1,
                "converged": bool(gap1 > 1e-4 and wcc_gap1 > 1e-3),
                "trs_ok": trs_info["trs_ok"],
                "trs_max_diff_eV": trs_info["trs_max_diff_eV"],
                "min_direct_gap_eV": gap1,
                "wcc_min_gap": wcc_gap1,
                "wcc": wcc1,
            }

        nk1_f = max(nk1 + 6, int(np.ceil(1.5 * nk1)))
        nk2_f = max(nk2 + 6, int(np.ceil(1.5 * nk2)))
        if nk2_f % 2 == 0:
            nk2_f += 1
        z2_2, gap2, wcc_gap2, wcc2 = _run_wl(nk1_f, nk2_f)
        min_gap = min(gap1, gap2)
        wcc_gap = min(wcc_gap1, wcc_gap2)
        conv = (z2_1 == z2_2) and (min_gap > 1e-4) and (wcc_gap > 1e-3)
        return {
            "z2": z2_2,
            "z2_coarse": z2_1,
            "converged": bool(conv),
            "trs_ok": trs_info["trs_ok"],
            "trs_max_diff_eV": trs_info["trs_max_diff_eV"],
            "min_direct_gap_eV": min_gap,
            "wcc_min_gap": wcc_gap,
            "nk1_fine": nk1_f,
            "nk2_fine": nk2_f,
            "wcc": wcc2,
        }

    def z2_3d_invariants(self, nk1: int, nk2: int, n_occ: int, *, trs_tol_eV: float = 1e-4) -> dict[str, Any]:
        """Compute 3D Z2 topological indices (nu0; nu1, nu2, nu3) from the 6 TRIM planes."""
        p_x0 = self.wilson_loop_z2_2d(nk1, nk2, n_occ, plane_axes=(1, 2), k_perp_frac=0.0, trs_tol_eV=trs_tol_eV)
        p_x5 = self.wilson_loop_z2_2d(nk1, nk2, n_occ, plane_axes=(1, 2), k_perp_frac=0.5, trs_tol_eV=trs_tol_eV)
        p_y0 = self.wilson_loop_z2_2d(nk1, nk2, n_occ, plane_axes=(0, 2), k_perp_frac=0.0, trs_tol_eV=trs_tol_eV)
        p_y5 = self.wilson_loop_z2_2d(nk1, nk2, n_occ, plane_axes=(0, 2), k_perp_frac=0.5, trs_tol_eV=trs_tol_eV)
        p_z0 = self.wilson_loop_z2_2d(nk1, nk2, n_occ, plane_axes=(0, 1), k_perp_frac=0.0, trs_tol_eV=trs_tol_eV)
        p_z5 = self.wilson_loop_z2_2d(nk1, nk2, n_occ, plane_axes=(0, 1), k_perp_frac=0.5, trs_tol_eV=trs_tol_eV)
        planes = [p_x0, p_x5, p_y0, p_y5, p_z0, p_z5]
        if any(p["z2"] is None for p in planes):
            return {"nu": None, "converged": False, "planes": planes}
        nu0 = (p_x0["z2"] + p_x5["z2"]) % 2
        nu1 = p_x5["z2"]
        nu2 = p_y5["z2"]
        nu3 = p_z5["z2"]
        return {
            "nu": [int(nu0), int(nu1), int(nu2), int(nu3)],
            "strong_z2": int(nu0),
            "weak_z2": [int(nu1), int(nu2), int(nu3)],
            "converged": all(p["converged"] for p in planes),
            "min_direct_gap_eV": min(p["min_direct_gap_eV"] for p in planes),
            "planes": {k: {kk: vv for kk, vv in v.items() if kk != "wcc"} for k, v in zip(["x0", "x0.5", "y0", "y0.5", "z0", "z0.5"], planes)},
        }


def generate_trims(periodic_axes: tuple[bool, bool, bool]) -> np.ndarray:
    """Generate lattice-agnostic Time-Reversal Invariant Momenta (2^d points in {0, 0.5})."""
    choices = [[0.0, 0.5] if p else [0.0] for p in periodic_axes]
    pts = [(x, y, z) for x in choices[0] for y in choices[1] for z in choices[2]]
    return np.asarray(pts, dtype=np.float64)


def generate_high_symmetry_kpath(
    model: WannierModel,
    *,
    points_per_segment: int = 40,
) -> dict[str, Any]:
    """Generate a lattice-agnostic high-symmetry fractional k-path tailored to model dimensionality and lattice geometry."""
    axes = model.periodic_axis_indices
    ndim = len(axes)
    nodes: list[tuple[str, list[float]]] = []

    if ndim == 0:
        nodes = [("G", [0.0, 0.0, 0.0])]
    elif ndim == 1:
        ax = axes[0]
        p0 = [0.0, 0.0, 0.0]
        p1 = [0.0, 0.0, 0.0]
        p1[ax] = 0.5
        p2 = [0.0, 0.0, 0.0]
        p2[ax] = -0.5
        nodes = [("G", p0), ("X", p1), ("-X", p2), ("G", p0)]
    elif ndim == 2:
        ax1, ax2 = axes
        a1 = model.lattice[:, ax1]
        a2 = model.lattice[:, ax2]
        n1 = float(np.linalg.norm(a1))
        n2 = float(np.linalg.norm(a2))
        cos_theta = float(np.dot(a1, a2) / max(n1 * n2, 1e-12))

        def _pt(u: float, v: float) -> list[float]:
            q = [0.0, 0.0, 0.0]
            q[ax1] = u
            q[ax2] = v
            return q

        if abs(n1 - n2) / max(n1, n2, 1e-12) < 1e-3 and abs(abs(cos_theta) - 0.5) < 1e-3:
            # Hexagonal 2D BZ: Gamma -> M -> K -> Gamma
            k_pt = _pt(1.0 / 3.0, 1.0 / 3.0) if cos_theta < 0 else _pt(1.0 / 3.0, -1.0 / 3.0)
            nodes = [("G", _pt(0.0, 0.0)), ("M", _pt(0.5, 0.0)), ("K", k_pt), ("G", _pt(0.0, 0.0))]
        else:
            nodes = [
                ("G", _pt(0.0, 0.0)),
                ("X", _pt(0.5, 0.0)),
                ("M", _pt(0.5, 0.5)),
                ("Y", _pt(0.0, 0.5)),
                ("G", _pt(0.0, 0.0)),
            ]
    else:
        # 3D general path across key high-symmetry TRIMs/zone edges
        nodes = [
            ("G", [0.0, 0.0, 0.0]),
            ("X", [0.5, 0.0, 0.0]),
            ("M", [0.5, 0.5, 0.0]),
            ("G", [0.0, 0.0, 0.0]),
            ("Z", [0.0, 0.0, 0.5]),
            ("R", [0.5, 0.5, 0.5]),
            ("A", [0.5, 0.0, 0.5]),
            ("G", [0.0, 0.0, 0.0]),
        ]

    if len(nodes) == 1:
        kpts = np.array([nodes[0][1]], dtype=np.float64)
        return {
            "k_fracs": kpts,
            "s_dist": np.array([0.0]),
            "labels": [nodes[0][0]],
            "tick_positions": [0.0],
        }

    k_list: list[np.ndarray] = []
    s_list: list[float] = []
    tick_pos: list[float] = [0.0]
    labels: list[str] = [nodes[0][0]]
    s_cur = 0.0
    B_col = model.rlat

    for i in range(len(nodes) - 1):
        p0 = np.asarray(nodes[i][1], dtype=np.float64)
        p1 = np.asarray(nodes[i + 1][1], dtype=np.float64)
        seg_len = float(np.linalg.norm(B_col @ (p1 - p0)))
        ts = np.linspace(0.0, 1.0, points_per_segment, endpoint=(i == len(nodes) - 2))
        for t in ts:
            k_list.append(p0 + t * (p1 - p0))
            s_list.append(s_cur + t * seg_len)
        s_cur += seg_len
        tick_pos.append(s_cur)
        labels.append(nodes[i + 1][0])

    return {
        "k_fracs": np.asarray(k_list, dtype=np.float64),
        "s_dist": np.asarray(s_list, dtype=np.float64),
        "labels": labels,
        "tick_positions": tick_pos,
    }
