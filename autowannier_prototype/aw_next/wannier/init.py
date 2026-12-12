"""SCDM-k (with exact frozen-subspace completion) and symmetry-preserving PDWF initializers."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.linalg as la
from scipy.special import erfc

from ..ir import AWError, ERR_RUNTIME, ERR_USAGE, OrbitalShell


def scdm_weights(
    energies: np.ndarray,
    kind: str,
    mu: float,
    sigma: float,
    *,
    mix: float = 0.5,
) -> np.ndarray:
    e = np.asarray(energies, dtype=np.float64)
    if kind not in ("isolated", "erfc", "gaussian", "mixture"):
        raise AWError(ERR_USAGE, f"Unknown SCDM kernel: {kind}")
    if not (np.isfinite(mu) and np.isfinite(sigma) and sigma > 0):
        raise AWError(ERR_USAGE, f"Invalid SCDM mu={mu}, sigma={sigma}")
    if kind == "isolated":
        return np.ones_like(e)
    if kind == "erfc":
        return 0.5 * erfc((e - mu) / sigma)
    if kind == "gaussian":
        return np.exp(-(((e - mu) / sigma) ** 2))
    return mix * (0.5 * erfc((e - mu) / sigma)) + (1.0 - mix) * np.exp(-(((e - mu) / sigma) ** 2))


def weighted_adjoint(
    C: np.ndarray,
    w: np.ndarray,
    *,
    overlap: Optional[np.ndarray] = None,
    basis: str = "lowdin",
) -> np.ndarray:
    if basis not in ("pao", "lowdin", "dual", "mulliken"):
        raise AWError(ERR_USAGE, f"scdm_basis must be pao, lowdin, dual, or mulliken; got {basis}")
    if basis == "pao":
        V = C.copy()
    elif basis in ("dual", "mulliken"):
        if overlap is None:
            raise AWError(ERR_USAGE, f"scdm_basis={basis} requires S(k)")
        V = overlap @ C
    else:
        if overlap is None:
            raise AWError(ERR_USAGE, "scdm_basis=lowdin requires S(k)")
        S_h = 0.5 * (overlap + overlap.conj().T)
        vals, vecs = la.eigh(S_h)
        vals = np.maximum(vals, 0.0)
        S_half = vecs @ (np.sqrt(vals)[:, None] * vecs.conj().T)
        V = S_half @ C
    V = V * w[None, :]
    return V.conj().T


def select_columns(
    X_list: list[np.ndarray],
    nw: int,
    *,
    anchor: str = "optimal",
    fixed_columns: Optional[list[int]] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if anchor not in ("optimal", "gamma"):
        raise AWError(ERR_USAGE, f"scdm_anchor must be optimal or gamma, got {anchor}")
    if fixed_columns is not None:
        cols = [int(c) for c in fixed_columns]
        score = min(float(np.min(la.eigvalsh(x[:, cols].conj().T @ x[:, cols]))) for x in X_list)
        row = {"anchor_index": 0, "columns": cols, "min_eigenvalue": score, "fixed": True}
        return row, [row]

    anchors = [0] if anchor == "gamma" else list(range(len(X_list)))
    cache: dict[tuple[int, ...], float] = {}
    rows: list[dict[str, Any]] = []
    best: Optional[dict[str, Any]] = None
    for a in anchors:
        _, _, piv = la.qr(X_list[a], mode="economic", pivoting=True)
        cols = [int(c) for c in piv[:nw]]
        key = tuple(cols)
        if key not in cache:
            cache[key] = min(
                float(np.min(la.eigvalsh(0.5 * (x[:, cols].conj().T @ x[:, cols] + (x[:, cols].conj().T @ x[:, cols]).conj().T))))
                for x in X_list
            )
        score = cache[key]
        row = {"anchor_index": a, "columns": cols, "min_eigenvalue": score}
        rows.append(row)
        if best is None or score > best["min_eigenvalue"]:
            best = row
    assert best is not None
    return best, rows


def frozen_indices(
    energies: np.ndarray,
    fermi: float,
    bounds: Optional[tuple[float, float]] = None,
    halfwidth: float = 2.0,
) -> list[int]:
    lo, hi = (-halfwidth, halfwidth) if bounds is None else bounds
    e = np.asarray(energies, dtype=np.float64)
    return [int(i) for i in np.where((e >= fermi + lo) & (e <= fermi + hi))[0]]


def frozen_complete(
    U0: np.ndarray,
    X: np.ndarray,
    energies: np.ndarray,
    fermi: float,
    halfwidth: float,
    w: np.ndarray,
    *,
    align: bool = True,
    bounds: Optional[tuple[float, float]] = None,
    indices: Optional[list[int]] = None,
    allow_rank_deficient_alignment: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Keep specified eigenstates exact (||(I - U U^H) F||_F <= 1e-8) and complete the remaining subspace."""
    nb, nw = U0.shape
    selected = frozen_indices(energies, fermi, bounds=bounds, halfwidth=halfwidth) if indices is None else list(indices)
    frozen = sorted(set(selected))
    nf = len(frozen)
    if nf > nw:
        raise AWError(ERR_RUNTIME, f"Frozen count {nf} exceeds num_wann={nw}")
    if nf == 0:
        svals = la.svdvals(X)
        return U0.copy(), {
            "frozen_count": 0,
            "freeze_projector_error": 0.0,
            "complement_rank": nw,
            "gauge_min_singular": float(np.min(svals)) if len(svals) else 0.0,
            "projector_distance": 0.0,
        }

    F = np.eye(nb, dtype=np.complex128)[:, frozen]
    unfrozen = [i for i in range(nb) if i not in frozen]
    nr = nw - nf
    if len(unfrozen) < nr:
        raise AWError(ERR_RUNTIME, f"Insufficient unfrozen bands ({len(unfrozen)} < {nr})")

    B_sub = U0[unfrozen, :]
    keep: list[int] = []
    if B_sub.size > 0:
        u_b, s_b, _ = la.svd(B_sub, full_matrices=True)
        if len(s_b) > 0:
            thr = 1e-12 * max(1.0, float(np.max(s_b)))
            keep = [int(i) for i in np.where(s_b > thr)[0]]
    else:
        u_b = np.zeros((0, 0), dtype=np.complex128)

    if nr > 0:
        w_sub = np.asarray(w, dtype=np.float64)[unfrozen]
        if len(keep) >= nr:
            R_sub = u_b[:, keep]
            M = R_sub.conj().T @ ((w_sub[:, None] ** 2) * R_sub)
            M = 0.5 * (M + M.conj().T)
            _, evecs = la.eigh(M)
            free = np.zeros((nb, nr), dtype=np.complex128)
            free[unfrozen, :] = R_sub @ evecs[:, -nr:]
        else:
            R_keep = u_b[:, keep] if keep else np.zeros((len(unfrozen), 0), dtype=np.complex128)
            comp_idx = [i for i in range(len(unfrozen)) if i not in keep]
            R_comp = u_b[:, comp_idx]
            need = nr - len(keep)
            M_c = R_comp.conj().T @ ((w_sub[:, None] ** 2) * R_comp)
            M_c = 0.5 * (M_c + M_c.conj().T)
            _, evecs_c = la.eigh(M_c)
            R_extra = R_comp @ evecs_c[:, -need:]
            free = np.zeros((nb, nr), dtype=np.complex128)
            free[unfrozen, :] = np.hstack([R_keep, R_extra])
        Q = np.hstack([F, free])
    else:
        Q = F

    u_p, s_p, vh_p = la.svd(Q.conj().T @ X, full_matrices=True)
    tol = 1e-12 * max(1.0, float(np.max(s_p))) if len(s_p) else 1e-12
    alignment_rank = int(np.sum(s_p > tol))
    if align and alignment_rank < nw and not allow_rank_deficient_alignment:
        raise AWError(ERR_RUNTIME, "Frozen SCDM gauge alignment is rank deficient")
    U = Q @ (u_p @ vh_p) if align else Q

    freeze_error = float(la.norm((np.eye(nb, dtype=np.complex128) - U @ U.conj().T) @ F))
    orth_error = float(la.norm(U.conj().T @ U - np.eye(nw, dtype=np.complex128)))
    if freeze_error > 1e-8 or orth_error > 1e-8:
        raise AWError(
            ERR_RUNTIME,
            f"Frozen SCDM constraint/orthogonality failure: freeze_error={freeze_error:.3e}, orth={orth_error:.3e}",
        )
    proj_dist = float(la.norm(U @ U.conj().T - U0 @ U0.conj().T))
    return U, {
        "frozen_count": nf,
        "freeze_projector_error": freeze_error,
        "orthogonality_error": orth_error,
        "complement_rank": len(keep),
        "gauge_min_singular": float(np.min(s_p)) if len(s_p) else 0.0,
        "alignment_rank": alignment_rank,
        "projector_distance": proj_dist,
    }


def scdm_init(
    E_list: list[np.ndarray],
    C_list: list[np.ndarray],
    S_list: list[np.ndarray],
    nw: int,
    *,
    kernel: str = "gaussian",
    mu: float = 0.0,
    sigma: float = 2.0,
    basis: str = "lowdin",
    anchor: str = "optimal",
    frozen_ids: Optional[list[list[int]]] = None,
    frozen_bounds: Optional[tuple[float, float]] = None,
    fermi: float = 0.0,
    allow_rank_deficient_init: bool = True,
    fixed_columns: Optional[list[int]] = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Construct initial Wannier subspace frames U_init[k] (nb x nw) via SCDM-k."""
    nk = len(C_list)
    X_list = [
        weighted_adjoint(C_list[k], scdm_weights(E_list[k], kernel, mu, sigma), overlap=S_list[k], basis=basis)
        for k in range(nk)
    ]
    selected, candidates = select_columns(X_list, nw, anchor=anchor, fixed_columns=fixed_columns)
    cols = selected["columns"]
    U_list: list[np.ndarray] = []
    min_gram = float("inf")
    for k in range(nk):
        A = X_list[k][:, cols]
        u, s, vh = la.svd(A, full_matrices=False)
        smax = float(np.max(s)) if len(s) else 0.0
        smin = float(np.min(s)) if len(s) else 0.0
        min_gram = min(min_gram, smin ** 2)
        if not allow_rank_deficient_init and smin <= 1e-12 * max(1.0, smax):
            raise AWError(ERR_RUNTIME, f"SCDM selected columns rank deficient at k={k} (s_min={smin:.3e})")
        U_list.append(u @ vh)

    frozen_audit: list[dict[str, Any]] = []
    if frozen_ids is not None or frozen_bounds is not None:
        for k in range(nk):
            w_k = scdm_weights(E_list[k], kernel, mu, sigma)
            ids_k = frozen_ids[k] if frozen_ids is not None else None
            U_k, aud = frozen_complete(
                U_list[k],
                X_list[k][:, cols],
                E_list[k],
                fermi,
                2.0,
                w_k,
                align=True,
                bounds=frozen_bounds,
                indices=ids_k,
            )
            U_list[k] = U_k
            frozen_audit.append(aud)

    return U_list, {
        "method": "scdm",
        "kernel": kernel,
        "basis": basis,
        "mu_eV": mu,
        "sigma_eV": sigma,
        "selected": selected,
        "candidates": candidates,
        "min_gram_eigenvalue": min_gram,
        "frozen_audit": frozen_audit if frozen_audit else None,
    }


def select_pdwf_projector_sets(
    shells: list[OrbitalShell],
    E_list: list[np.ndarray],
    C_list: list[np.ndarray],
    S_list: list[np.ndarray],
    target_ids: list[list[int]],
    *,
    min_nw: int,
    max_nw: int,
    max_sets: int = 3,
    max_k_sample: int = 16,
) -> list[list[int]]:
    """Select symmetry-preserving complete-shell PDWF projector sets ranked by Lowdin target weight."""
    if not shells:
        return []
    n_ao = C_list[0].shape[0]
    nk = len(E_list)
    active_ks = [k for k in range(nk) if target_ids[k]]
    if not active_ks:
        active_ks = list(range(nk))
    step = max(1, (len(active_ks) + max_k_sample - 1) // max_k_sample)
    ks_use = active_ks[::step]

    orb_w = np.zeros(n_ao, dtype=np.float64)
    for k in ks_use:
        nb_k = C_list[k].shape[1]
        tset = set(target_ids[k])
        tids = list(range(max(target_ids[k]) + 1)) if target_ids[k] else list(range(nb_k))
        Sk = 0.5 * (S_list[k] + S_list[k].conj().T)
        vals, vecs = la.eigh(Sk)
        S_half = vecs @ (np.sqrt(np.maximum(vals, 0.0))[:, None] * vecs.conj().T)
        C_low = S_half @ C_list[k][:, tids]
        weights = np.array([2.0 if b in tset else 1.0 for b in tids], dtype=np.float64)
        orb_w += np.sum(weights[None, :] * (np.abs(C_low) ** 2), axis=1)
    orb_w /= max(1, len(ks_use))

    groups: dict[tuple[str, int, int], list[OrbitalShell]] = {}
    for sh in shells:
        groups.setdefault((sh.species, sh.shell_in_atom, sh.l), []).append(sh)

    scored: list[dict[str, Any]] = []
    for (species, shell_in_atom, l_val), shs in groups.items():
        orbs = sorted(idx for sh in shs for idx in range(sh.start, sh.stop))
        w_mean = float(np.mean(orb_w[orbs])) if orbs else 0.0
        scored.append({"key": (species, shell_in_atom, l_val), "species": species, "l": l_val, "orbs": orbs, "weight": w_mean})
    scored.sort(key=lambda g: -g["weight"])

    seen_sl: set[tuple[str, int]] = set()
    primary: list[dict[str, Any]] = []
    secondary: list[dict[str, Any]] = []
    for g in scored:
        sl = (g["species"], g["l"])
        if 0 <= g["l"] <= 2 and sl not in seen_sl:
            seen_sl.add(sl)
            primary.append(g)
        else:
            secondary.append(g)
    ordered = primary + secondary

    sets: list[list[int]] = []
    acc: list[int] = []
    seen_sizes: set[int] = set()
    for g in ordered:
        nw_cur = len(acc) + len(g["orbs"])
        if nw_cur > max_nw:
            continue
        acc.extend(g["orbs"])
        if nw_cur >= min_nw and nw_cur not in seen_sizes:
            seen_sizes.add(nw_cur)
            sets.append(sorted(acc))
            if len(sets) >= max_sets:
                break
    return sets


def pdwf_init(
    E_list: list[np.ndarray],
    C_list: list[np.ndarray],
    S_list: list[np.ndarray],
    projector_ids: list[int],
    *,
    mandatory_frozen_ids: Optional[list[list[int]]] = None,
    pmax: float = 0.95,
    pmin: float = 0.05,
    froz_max_eV: Optional[float] = None,
) -> tuple[list[np.ndarray], list[list[int]], list[list[int]], dict[str, Any]]:
    """PDWF initial subspace (Qiao, Pizzi & Marzari 2023) in non-orthogonal AO basis."""
    ids = [int(i) for i in projector_ids]
    nw = len(ids)
    nk = len(E_list)
    U_list: list[np.ndarray] = []
    frozen_all: list[list[int]] = []
    outer_all: list[list[int]] = []
    capped = 0
    relaxed_outer = 0

    for k in range(nk):
        nb_k = C_list[k].shape[1]
        X = (S_list[k] @ C_list[k])[ids, :]
        S_II = S_list[k][np.ix_(ids, ids)]
        S_II = 0.5 * (S_II + S_II.conj().T)
        vals, vecs = la.eigh(S_II)
        if float(np.min(vals)) <= 1e-10:
            raise AWError(ERR_RUNTIME, f"PDWF projector overlap S_II is singular at k={k}")
        isq = vecs @ ((1.0 / np.sqrt(vals))[:, None] * vecs.conj().T)
        A = (isq @ X).conj().T  # shape (nb_k, nw)
        p = np.sum(np.abs(A) ** 2, axis=1)

        must_k = sorted(set(mandatory_frozen_ids[k])) if mandatory_frozen_ids is not None else []
        if len(must_k) > nw:
            raise AWError(ERR_RUNTIME, f"PDWF mandatory frozen count {len(must_k)} exceeds num_wann={nw} at k={k}")
        extra_mask = p >= pmax
        if froz_max_eV is not None:
            extra_mask = extra_mask | (E_list[k] <= froz_max_eV)
        extra_fr = [int(b) for b in np.where(extra_mask)[0] if b not in must_k]
        if len(must_k) + len(extra_fr) > nw:
            keep_extra = nw - len(must_k)
            extra_fr.sort(key=lambda b: float(p[b]), reverse=True)
            fr = sorted(must_k + extra_fr[:keep_extra])
            capped += 1
        else:
            fr = sorted(must_k + extra_fr)

        ou = sorted(set(int(b) for b in np.where(p >= pmin)[0]) | set(fr))
        free = [b for b in ou if b not in fr]
        nr = nw - len(fr)
        min_free = min(nb_k - len(fr), nr + 2 if nr > 0 else 0)
        if len(free) < min_free:
            rem = [b for b in range(nb_k) if b not in ou]
            rem.sort(key=lambda b: float(p[b]), reverse=True)
            ou = sorted(ou + rem[: min_free - len(free)])
            free = [b for b in ou if b not in fr]
            relaxed_outer += 1
        if len(free) < nr:
            raise AWError(ERR_RUNTIME, f"PDWF outer manifold has fewer free states than needed at k={k}")

        Uk = np.zeros((nb_k, nw), dtype=np.complex128)
        for j, b in enumerate(fr):
            Uk[b, j] = 1.0
        if nr > 0:
            u_f, _, _ = la.svd(A[free, :], full_matrices=True)
            Uk[free, len(fr) :] = u_f[:, :nr]
        U_list.append(Uk)
        frozen_all.append(fr)
        outer_all.append(ou)

    return U_list, frozen_all, outer_all, {
        "method": "pdwf",
        "projector_ids": ids,
        "pmax": pmax,
        "pmin": pmin,
        "kpoints_frozen_capped": capped,
        "kpoints_outer_relaxed": relaxed_outer,
    }
