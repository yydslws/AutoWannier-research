"""Riemannian Stiefel & Grassmann optimization for MLWF, damped SMV, and frozen-exact joint manifold disentanglement."""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import scipy.linalg as la

from ..ir import AWError, ERR_RUNTIME, ERR_USAGE
from .kmesh import KPoint, Neighbor
from .spread import (
    compute_hamiltonian_smoothness_and_grad,
    compute_spread_and_grad,
    project_stiefel_tangent,
    retract_stiefel,
    validate_spread_form,
)


def _real_inner(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sum(np.real(np.conj(A) * B)))


def _riemannian_optimize(
    fg_fn,
    proj_fn,
    retract_fn,
    x0: np.ndarray,
    *,
    optimizer: str = "cg",
    iterations: int = 300,
    g_tol: float = 1e-6,
    f_tol: float = 1e-10,
    seconds: float = 120.0,
    lbfgs_m: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    x = retract_fn(x0.copy())
    f_val, g_euc = fg_fn(x, True)
    g = proj_fn(g_euc, x)
    g_norm = float(np.max(np.abs(g))) if g.size else 0.0

    direction = -g
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    converged = g_norm <= g_tol
    stop_reason = "g_tol" if converged else "iteration_limit"
    actual_iters = 0
    f_prev = f_val
    prev_alpha = 1.0
    prev_slope = 0.0

    for it in range(1, iterations + 1):
        if converged:
            break
        if (time.perf_counter() - t0) >= seconds:
            stop_reason = "time_limit"
            break
        actual_iters = it

        if _real_inner(g, direction) >= 0.0:
            direction = -g

        slope = _real_inner(g, direction)
        dir_inf = float(np.max(np.abs(direction))) if direction.size else 0.0
        if optimizer == "lbfgs" and s_hist:
            alpha = 1.0 if dir_inf <= 10.0 else min(1.0, 2.0 / dir_inf)
        elif it > 1 and prev_slope < 0.0 and slope < 0.0:
            alpha = min(2.0, max(1e-3, prev_alpha * min(2.0, prev_slope / slope)))
            if dir_inf > 2.0:
                alpha = min(alpha, 1.0 / dir_inf)
        else:
            alpha = min(1.0, 0.5 / max(0.5, dir_inf))
        accepted = False
        x_trial = x
        f_trial = f_val
        for _ in range(25):
            x_trial = retract_fn(x + alpha * direction)
            f_trial, _ = fg_fn(x_trial, False)
            if f_trial <= f_val + 1e-4 * alpha * slope or abs(f_trial - f_val) <= 1e-13 * max(1.0, abs(f_val)):
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            # Fallback to steepest descent step
            direction = -g
            slope = _real_inner(g, direction)
            g_inf = float(np.max(np.abs(g))) if g.size else 0.0
            alpha = min(0.5, 0.25 / max(0.25, g_inf))
            for _ in range(25):
                x_trial = retract_fn(x + alpha * direction)
                f_trial, _ = fg_fn(x_trial, False)
                if f_trial <= f_val + 1e-4 * alpha * slope:
                    accepted = True
                    break
                alpha *= 0.5

        if not accepted:
            stop_reason = "linesearch_stalled"
            break
        prev_alpha = alpha
        prev_slope = slope

        f_new, g_new_euc = fg_fn(x_trial, True)
        g_new = proj_fn(g_new_euc, x_trial)
        g_norm = float(np.max(np.abs(g_new))) if g_new.size else 0.0

        s_vec = proj_fn(x_trial - x, x_trial)
        g_trans = proj_fn(g, x_trial)
        y_vec = g_new - g_trans

        if g_norm <= g_tol:
            x = x_trial
            f_val = f_new
            g = g_new
            converged = True
            stop_reason = "g_tol"
            break
        if abs(f_prev - f_new) <= f_tol * max(1.0, abs(f_new)) and it > 5 and g_norm <= max(10.0 * g_tol, 1e-4):
            x = x_trial
            f_val = f_new
            g = g_new
            converged = True
            stop_reason = "f_tol"
            break

        if optimizer == "lbfgs":
            sy = _real_inner(s_vec, y_vec)
            if sy > 1e-14:
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)
                if len(s_hist) > lbfgs_m:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)
            q = g_new.copy()
            alphas_q: list[float] = []
            for s_i, y_i, rho_i in reversed(list(zip(s_hist, y_hist, rho_hist))):
                a_i = rho_i * _real_inner(s_i, q)
                alphas_q.append(a_i)
                q = q - a_i * y_i
            if s_hist:
                sy_last = _real_inner(s_hist[-1], y_hist[-1])
                yy_last = _real_inner(y_hist[-1], y_hist[-1])
                gamma = sy_last / max(yy_last, 1e-16)
            else:
                gamma = 1.0
            r = gamma * q
            for (s_i, y_i, rho_i), a_i in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas_q)):
                b_i = rho_i * _real_inner(y_i, r)
                r = r + s_i * (a_i - b_i)
            direction = proj_fn(-r, x_trial)
        else:
            # Polak-Ribiere+ CG with transport
            gg_old = max(_real_inner(g, g), 1e-30)
            beta = max(0.0, _real_inner(g_new, g_new - g_trans) / gg_old)
            d_trans = proj_fn(direction, x_trial)
            direction = -g_new + beta * d_trans

        x = x_trial
        f_prev = f_val
        f_val = f_new
        g = g_new

    return x, {
        "converged": converged,
        "stop_reason": stop_reason,
        "iterations": actual_iters,
        "seconds": time.perf_counter() - t0,
        "final_objective": float(f_val),
        "projected_gradient_inf": float(g_norm),
    }


def optimize_mlwf(
    kpoints: list[KPoint],
    U_init: list[np.ndarray],
    *,
    optimizer: str = "cg",
    spread_form: str = "standard",
    iterations: int = 300,
    g_tol: float = 1e-6,
    seconds: float = 120.0,
    anchor_ref: Optional[np.ndarray] = None,
    anchor_gamma: float = 0.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Optimize Wannier gauge/subspace on the product Stiefel manifold."""
    validate_spread_form(spread_form)
    if optimizer not in ("cg", "lbfgs"):
        raise AWError(ERR_USAGE, f"mlwf optimizer must be 'cg' or 'lbfgs', got {optimizer!r}")
    nk = len(U_init)
    nb, nw = U_init[0].shape
    x0 = np.stack(U_init, axis=2).astype(np.complex128)
    init_val, _ = compute_spread_and_grad(kpoints, x0, spread_form=spread_form, need_grad=False)

    def fg_fn(x: np.ndarray, need_grad: bool):
        return compute_spread_and_grad(
            kpoints,
            x,
            spread_form=spread_form,
            need_grad=need_grad,
            anchor_ref=anchor_ref,
            anchor_gamma=anchor_gamma,
        )

    x_opt, stats = _riemannian_optimize(
        fg_fn,
        project_stiefel_tangent,
        retract_stiefel,
        x0,
        optimizer=optimizer,
        iterations=iterations,
        g_tol=g_tol,
        seconds=seconds,
    )
    stats["initial_objective"] = float(init_val)
    stats["mode"] = f"mlwf_{optimizer}"
    stats["spread_form"] = spread_form
    return [x_opt[:, :, ik].copy() for ik in range(nk)], stats


def _decompose_frozen(
    U_init: list[np.ndarray],
    frozen_ids: list[list[int]],
    *,
    max_proj_err: float = 0.35,
) -> tuple[list[list[int]], list[np.ndarray], list[np.ndarray], float]:
    nk = len(U_init)
    nb, nw = U_init[0].shape
    unfrozen_ids: list[list[int]] = []
    Q0: list[np.ndarray] = []
    W0: list[np.ndarray] = []
    proj_err_max = 0.0
    for k in range(nk):
        frz = sorted(set(frozen_ids[k]))
        nf = len(frz)
        if nf > nw:
            raise AWError(ERR_RUNTIME, f"Frozen count {nf} exceeds num_wann={nw} at k={k}")
        unfrz = [i for i in range(nb) if i not in frz]
        nu = len(unfrz)
        nr = nw - nf
        unfrozen_ids.append(unfrz)
        if nr > 0:
            A_u = U_init[k][unfrz, :]
            u, s, _ = la.svd(A_u, full_matrices=True)
            if u.shape[1] < nr:
                raise AWError(ERR_RUNTIME, f"Insufficient unfrozen rank at k={k}")
            Qk = u[:, :nr].astype(np.complex128)
        else:
            Qk = np.zeros((nu, 0), dtype=np.complex128)
        Q0.append(Qk)
        V = np.zeros((nb, nw), dtype=np.complex128)
        for col, r in enumerate(frz):
            V[r, col] = 1.0
        if nr > 0:
            V[unfrz, nf:] = Qk
        uw, _, vhw = la.svd(V.conj().T @ U_init[k], full_matrices=True)
        Wk = (uw @ vhw).astype(np.complex128)
        err = float(la.norm(V @ Wk - U_init[k]))
        if err > max_proj_err:
            raise AWError(ERR_RUNTIME, f"Frozen decomposition error {err:.3f} > {max_proj_err} at k={k}")
        proj_err_max = max(proj_err_max, err)
        W0.append(Wk)
    return unfrozen_ids, Q0, W0, proj_err_max


def _build_V(nb: int, nw: int, frz: list[int], unfrz: list[int], Q: np.ndarray) -> np.ndarray:
    V = np.zeros((nb, nw), dtype=np.complex128)
    for col, r in enumerate(frz):
        V[r, col] = 1.0
    if Q.shape[1] > 0:
        V[unfrz, len(frz) :] = Q
    return V


def _contract_kpoints(
    kpoints: list[KPoint],
    frozen_ids: list[list[int]],
    target_ids: list[list[int]],
    *,
    U_init: Optional[list[np.ndarray]] = None,
    energies: Optional[list[np.ndarray]] = None,
    active_ids: Optional[list[list[int]]] = None,
    outer_pad_eV: float = 25.0,
) -> tuple[list[KPoint], dict[str, Any]]:
    nk = len(kpoints)
    nb = U_init[0].shape[0] if U_init is not None else (kpoints[0].neighbors[0].overlap.shape[0] if kpoints[0].neighbors else 0)
    if not kpoints[0].neighbors:
        return kpoints, {
            "outer_pad_eV": outer_pad_eV,
            "active_bands_min": nb,
            "active_bands_max": nb,
            "max_sv_before_clamp": 0.0,
            "clamped": False,
        }
    contracted_ids: list[list[int]] = []
    for k in range(nk):
        keep = set(frozen_ids[k]) | set(target_ids[k])
        allowed = (set(active_ids[k]) | keep) if active_ids is not None else set(range(nb))
        if energies is not None:
            Ek = energies[k]
            t_min = float(np.min(Ek[target_ids[k]])) if target_ids[k] else float(np.min(Ek))
            t_max = float(np.max(Ek[target_ids[k]])) if target_ids[k] else float(np.max(Ek))
            e_lo = t_min - outer_pad_eV
            e_hi = t_max + outer_pad_eV
            for b in sorted(allowed):
                in_win = (Ek[b] >= e_lo) and (Ek[b] <= e_hi)
                in_init = U_init is not None and float(la.norm(U_init[k][b, :])) > 1e-3
                if in_win or in_init:
                    ghost = any(float(la.norm(nei.overlap[b, :])) > 2.5 for nei in kpoints[k].neighbors)
                    if not ghost:
                        keep.add(b)
        else:
            for b in sorted(allowed):
                if not any(float(la.norm(nei.overlap[b, :])) > 2.0 for nei in kpoints[k].neighbors):
                    keep.add(b)
        min_keep = 0 if U_init is None else min(nb, U_init[0].shape[1])
        if len(keep) < min_keep:
            rem = [b for b in sorted(allowed) if b not in keep]
            if len(keep) + len(rem) < min_keep:
                rem = [b for b in range(nb) if b not in keep]
            rem.sort(key=lambda b: max(float(la.norm(nei.overlap[b, :])) for nei in kpoints[k].neighbors))
            for b in rem:
                keep.add(b)
                if len(keep) >= min_keep:
                    break
        contracted_ids.append(sorted(keep))

    new_kpts: list[KPoint] = []
    max_sv_before = 0.0
    max_sv_clamped = 0.0
    for k in range(nk):
        r_idx = contracted_ids[k]
        new_nbs: list[Neighbor] = []
        for nei in kpoints[k].neighbors:
            jk = nei.k_index
            c_idx = contracted_ids[jk]
            M = nei.overlap
            M_new = np.zeros_like(M)
            if r_idx and c_idx:
                M_sub = M[np.ix_(r_idx, c_idx)]
                u, s, vh = la.svd(M_sub, full_matrices=False)
                smax = float(np.max(s)) if len(s) else 0.0
                max_sv_before = max(max_sv_before, smax)
                if smax > 1.0 + 1e-12:
                    max_sv_clamped = max(max_sv_clamped, smax)
                    M_new[np.ix_(r_idx, c_idx)] = (u * np.minimum(s, 1.0)) @ vh
                else:
                    M_new[np.ix_(r_idx, c_idx)] = M_sub
            new_nbs.append(Neighbor(k_index=jk, b_vector=nei.b_vector.copy(), weight=nei.weight, overlap=M_new))
        new_kpts.append(KPoint(k_index=k, neighbors=new_nbs))

    return new_kpts, {
        "outer_pad_eV": outer_pad_eV,
        "active_bands_min": min(len(a) for a in contracted_ids),
        "active_bands_max": max(len(a) for a in contracted_ids),
        "max_sv_before_clamp": max_sv_before,
        "clamped": max_sv_clamped > 0.0,
    }


def optimize_damped_smv(
    kpoints: list[KPoint],
    U_init: list[np.ndarray],
    frozen_ids: list[list[int]],
    target_ids: list[list[int]],
    *,
    energies: Optional[list[np.ndarray]] = None,
    active_ids: Optional[list[list[int]]] = None,
    outer_pad_eV: float = 20.0,
    lambda_fid: float = 10.0,
    prox: float = 0.5,
    alpha: float = 0.2,
    iterations: int = 50,
    seconds: float = 120.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Frozen-exact damped SMV subspace optimization with target fidelity and SCDM proximal anchor."""
    K, cstats = _contract_kpoints(
        kpoints, frozen_ids, target_ids, U_init=U_init, energies=energies, active_ids=active_ids, outer_pad_eV=outer_pad_eV
    )
    nk = len(K)
    nb, nw = U_init[0].shape
    unfrozen_ids, Q0, _, _ = _decompose_frozen(U_init, frozen_ids)
    ut_local = [[i for i, b in enumerate(unfrozen_ids[k]) if b in set(target_ids[k])] for k in range(nk)]
    W0 = sum(nei.weight for nei in K[0].neighbors) or 1.0
    Q = [q.copy() for q in Q0]
    P0 = [q @ q.conj().T if q.shape[1] > 0 else np.zeros((len(unfrozen_ids[k]), len(unfrozen_ids[k])), dtype=np.complex128) for k, q in enumerate(Q0)]
    P_full = [_build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k]) @ _build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k]).conj().T for k in range(nk)]

    t0 = time.perf_counter()
    actual_iters = 0
    max_step = 0.0
    for it in range(1, iterations + 1):
        if (time.perf_counter() - t0) >= seconds:
            break
        actual_iters = it
        Q_next: list[np.ndarray] = []
        max_step = 0.0
        for k in range(nk):
            unfrz = unfrozen_ids[k]
            nu = len(unfrz)
            nr = Q[k].shape[1]
            if nr == 0:
                Q_next.append(Q[k])
                continue
            Z = np.zeros((nu, nu), dtype=np.complex128)
            for nei in K[k].neighbors:
                Mu = nei.overlap[unfrz, :]
                Z += nei.weight * (Mu @ P_full[nei.k_index] @ Mu.conj().T)
            if lambda_fid > 0.0:
                for idx in ut_local[k]:
                    Z[idx, idx] += lambda_fid * W0
            if prox > 0.0:
                Z += (prox * W0) * P0[k]
            Pk_cur = Q[k] @ Q[k].conj().T
            Z_tilde = ((1.0 - alpha) * W0) * Pk_cur + alpha * Z
            Z_tilde = 0.5 * (Z_tilde + Z_tilde.conj().T)
            _, evecs = la.eigh(Z_tilde)
            Qn = evecs[:, -nr:].astype(np.complex128)
            max_step = max(max_step, float(la.norm(Qn @ Qn.conj().T - Pk_cur)))
            Q_next.append(Qn)
        Q = Q_next
        for k in range(nk):
            Vk = _build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
            P_full[k] = Vk @ Vk.conj().T
        if max_step < 1e-6:
            break

    U_out: list[np.ndarray] = []
    for k in range(nk):
        Vk = _build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
        u, _, vh = la.svd(Vk.conj().T @ U_init[k], full_matrices=True)
        U_out.append(Vk @ (u @ vh))

    return U_out, {
        "mode": "damped_smv",
        "iterations": actual_iters,
        "converged": max_step < 1e-6,
        "seconds": time.perf_counter() - t0,
        "final_step_projector_diff": max_step,
        "contraction": cstats,
    }


def optimize_joint_manifold(
    kpoints: list[KPoint],
    U_init: list[np.ndarray],
    frozen_ids: list[list[int]],
    target_ids: list[list[int]],
    *,
    energies: Optional[list[np.ndarray]] = None,
    active_ids: Optional[list[list[int]]] = None,
    outer_pad_eV: float = 25.0,
    spread_form: str = "log",
    lambda_fid: float = 10.0,
    prox: float = 0.5,
    hamiltonian_weight: float = 0.0,
    hamiltonian_scale_eV: float = 1.0,
    iterations: int = 400,
    g_tol: float = 1e-5,
    seconds: float = 120.0,
    optimizer: str = "cg",
    use_grassmann: bool = True,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Frozen-exact joint (Q_k, W_k) manifold optimization over Gr(nu_k, nr_k) x U(nw)."""
    validate_spread_form(spread_form)
    K_c, cstats = _contract_kpoints(
        kpoints, frozen_ids, target_ids, U_init=U_init, energies=energies, active_ids=active_ids, outer_pad_eV=outer_pad_eV
    )
    nk = len(K_c)
    nb, nw = U_init[0].shape
    unfrozen_ids, Q0, W0_gauge, _ = _decompose_frozen(U_init, frozen_ids)
    ut_local = [[i for i, b in enumerate(unfrozen_ids[k]) if b in set(target_ids[k])] for k in range(nk)]
    W0_wt = sum(nei.weight for nei in K_c[0].neighbors) or 1.0
    scale = W0_wt / nk
    nu = [len(u) for u in unfrozen_ids]
    nr = [q.shape[1] for q in Q0]

    q_slices: list[slice] = []
    w_slices: list[slice] = []
    pos = 0
    for k in range(nk):
        q_slices.append(slice(pos, pos + nu[k] * nr[k]))
        pos += nu[k] * nr[k]
    for k in range(nk):
        w_slices.append(slice(pos, pos + nw * nw))
        pos += nw * nw
    total_len = pos

    def pack(Qs: list[np.ndarray], Ws: list[np.ndarray]) -> np.ndarray:
        vec = np.zeros(total_len, dtype=np.complex128)
        for k in range(nk):
            if nr[k] > 0:
                vec[q_slices[k]] = Qs[k].ravel()
            vec[w_slices[k]] = Ws[k].ravel()
        return vec

    def unpack_U(x: np.ndarray) -> np.ndarray:
        U_arr = np.zeros((nb, nw, nk), dtype=np.complex128)
        for k in range(nk):
            frz = frozen_ids[k]
            unfrz = unfrozen_ids[k]
            nf = len(frz)
            Wk = x[w_slices[k]].reshape(nw, nw)
            for j, r in enumerate(frz):
                U_arr[r, :, k] = Wk[j, :]
            if nr[k] > 0:
                Qk = x[q_slices[k]].reshape(nu[k], nr[k])
                U_arr[unfrz, :, k] = Qk @ Wk[nf:, :]
        return U_arr

    def make_fg(form: str):
        def _fg(x: np.ndarray, need_grad: bool) -> tuple[float, Optional[np.ndarray]]:
            U_arr = unpack_U(x)
            omega_val, GU = compute_spread_and_grad(K_c, U_arr, spread_form=form, need_grad=need_grad)
            val = omega_val
            if hamiltonian_weight > 0.0 and energies is not None:
                jh_val, GU_h = compute_hamiltonian_smoothness_and_grad(
                    K_c, U_arr, energies, scale_eV=hamiltonian_scale_eV, need_grad=need_grad
                )
                val += hamiltonian_weight * jh_val
                if need_grad and GU is not None and GU_h is not None:
                    GU = GU + hamiltonian_weight * GU_h
            for k in range(nk):
                if nr[k] == 0:
                    continue
                Qk = x[q_slices[k]].reshape(nu[k], nr[k])
                ut = ut_local[k]
                if lambda_fid > 0.0 and ut:
                    val += lambda_fid * scale * (len(ut) - float(np.sum(np.abs(Qk[ut, :]) ** 2)))
                if prox > 0.0:
                    ov = Q0[k].conj().T @ Qk
                    val += prox * scale * (nr[k] - float(np.sum(np.abs(ov) ** 2)))
            if not need_grad:
                return val, None
            assert GU is not None
            G = np.zeros(total_len, dtype=np.complex128)
            for k in range(nk):
                frz = frozen_ids[k]
                unfrz = unfrozen_ids[k]
                nf = len(frz)
                GUk = GU[:, :, k]
                Wk = x[w_slices[k]].reshape(nw, nw)
                GWk = np.zeros((nw, nw), dtype=np.complex128)
                for j, r in enumerate(frz):
                    GWk[j, :] = GUk[r, :]
                if nr[k] > 0:
                    Qk = x[q_slices[k]].reshape(nu[k], nr[k])
                    GU_u = GUk[unfrz, :]
                    GWk[nf:, :] = Qk.conj().T @ GU_u
                    GQk = GU_u @ Wk[nf:, :].conj().T
                    if lambda_fid > 0.0 and ut_local[k]:
                        GQk[ut_local[k], :] += (-2.0 * lambda_fid * scale) * Qk[ut_local[k], :]
                    if prox > 0.0:
                        ov = Q0[k].conj().T @ Qk
                        GQk += (-2.0 * prox * scale) * (Q0[k] @ ov)
                    G[q_slices[k]] = GQk.ravel()
                G[w_slices[k]] = GWk.ravel()
            return val, G
        return _fg

    fg_fn = make_fg(spread_form)

    def proj_fn(g: np.ndarray, x: np.ndarray) -> np.ndarray:
        g_out = g.copy()
        for k in range(nk):
            if nr[k] > 0:
                Qk = x[q_slices[k]].reshape(nu[k], nr[k])
                GQk = g_out[q_slices[k]].reshape(nu[k], nr[k])
                Aq = Qk.conj().T @ GQk
                if use_grassmann:
                    GQk = GQk - Qk @ Aq
                else:
                    GQk = GQk - Qk @ (0.5 * (Aq + Aq.conj().T))
                g_out[q_slices[k]] = GQk.ravel()
            Wk = x[w_slices[k]].reshape(nw, nw)
            GWk = g_out[w_slices[k]].reshape(nw, nw)
            Aw = Wk.conj().T @ GWk
            GWk = GWk - Wk @ (0.5 * (Aw + Aw.conj().T))
            g_out[w_slices[k]] = GWk.ravel()
        return g_out

    def retract_fn(x: np.ndarray) -> np.ndarray:
        x_out = x.copy()
        for k in range(nk):
            if nr[k] > 0:
                Qk = x_out[q_slices[k]].reshape(nu[k], nr[k])
                uq, _, vhq = la.svd(Qk, full_matrices=False)
                x_out[q_slices[k]] = (uq @ vhq).ravel()
            Wk = x_out[w_slices[k]].reshape(nw, nw)
            uw, _, vhw = la.svd(Wk, full_matrices=False)
            x_out[w_slices[k]] = (uw @ vhw).ravel()
        return x_out

    x0 = pack(Q0, W0_gauge)
    init_val, _ = fg_fn(x0, False)
    x_opt, stats = _riemannian_optimize(
        fg_fn,
        proj_fn,
        retract_fn,
        x0,
        optimizer=optimizer,
        iterations=iterations,
        g_tol=g_tol,
        seconds=seconds,
    )
    if (
        spread_form == "log"
        and stats.get("stop_reason") == "linesearch_stalled"
        and stats.get("iterations", 0) <= 5
        and iterations > 10
    ):
        warm_iters = min(30, max(10, iterations // 3))
        x_warm, warm_stats = _riemannian_optimize(
            make_fg("standard"),
            proj_fn,
            retract_fn,
            x0,
            optimizer=optimizer,
            iterations=warm_iters,
            g_tol=g_tol,
            seconds=max(1.0, seconds * 0.3),
        )
        rem_iters = max(1, iterations - warm_stats.get("iterations", warm_iters))
        x_opt, stats = _riemannian_optimize(
            fg_fn,
            proj_fn,
            retract_fn,
            x_warm,
            optimizer=optimizer,
            iterations=rem_iters,
            g_tol=g_tol,
            seconds=max(1.0, seconds - warm_stats.get("seconds", 0.0)),
        )
        stats["standard_warmup_iters"] = warm_stats.get("iterations", 0)
    U_arr_opt = unpack_U(x_opt)
    stats["initial_objective"] = float(init_val)
    stats["mode"] = "joint_manifold"
    stats["spread_form"] = spread_form
    stats["contraction"] = cstats
    return [U_arr_opt[:, :, k].copy() for k in range(nk)], stats
