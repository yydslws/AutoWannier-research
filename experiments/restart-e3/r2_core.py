"""Core grids, scoring, semi-core exclusion/guard, and dense overlap guard for R2."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from e1 import matrices
from tools.evaluation import AO, Model


LAMBDA0 = 1e-3
GUARD_SCALE = 1e-3
TAU_SC = 0.08


def adj(a):
    return a.conj().swapaxes(-1, -2)


def uniform_grid(n_mesh):
    g = np.arange(n_mesh, dtype=float) / n_mesh
    gx, gy = np.meshgrid(g, g, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)


def dev_kpoints(n_mesh=24):
    """Gamma-centered uniform 24x24 grid (576 pts), matching B0 and containing Gamma/M/K."""
    return uniform_grid(n_mesh)


def check_kpoints(n_mesh=48, coarse=24):
    """48x48 Gamma-centered grid minus 24x24 dev grid (1728 pts)."""
    ratio = n_mesh // coarse
    assert ratio * coarse == n_mesh
    pts = []
    for i in range(n_mesh):
        for j in range(n_mesh):
            if i % ratio == 0 and j % ratio == 0:
                continue
            pts.append((i / n_mesh, j / n_mesh, 0.0))
    return np.array(pts, dtype=float)


def val_kpoints():
    """Exact same 512 random validation points as E1c/E1e/E2 (unchanged)."""
    rng = np.random.default_rng(6120403)
    k = rng.random((512, 3))
    k[:, 2] = 0.0
    axis = rng.integers(2, size=len(k))
    for i, j in enumerate(axis):
        if k[i, j] >= 0.5:
            k[i, j] -= 1.0
        k[i, j] += 2.0 ** -54
    assert np.all((k[np.arange(len(k)), axis] * 2.0 ** 53) % 1 == 0.5)
    return k


def _torus_min_dist(a, b):
    a2 = a[:, :2] % 1.0
    b2 = b[:, :2] % 1.0
    d = np.abs(a2[:, None, :] - b2[None, :, :])
    d = np.minimum(d, 1.0 - d)
    return float(np.linalg.norm(d, axis=-1).min())


def assert_grids_disjoint(k_dev, k_chk, k_val):
    """Assert pairwise disjointness of dev, check, and validation k-sets on the 2D torus."""
    def as_set(arr):
        m = arr[:, :2] % 1.0
        return {(float(x), float(y)) for x, y in m}

    s_dev, s_chk, s_val = as_set(k_dev), as_set(k_chk), as_set(k_val)
    assert len(s_dev) == len(k_dev), "Duplicate points inside dev grid"
    assert len(s_chk) == len(k_chk), "Duplicate points inside check grid"
    assert len(s_val) == len(k_val), "Duplicate points inside val set"
    assert s_dev.isdisjoint(s_chk), "dev and check grids overlap"
    assert s_dev.isdisjoint(s_val), "dev and val grids overlap"
    assert s_chk.isdisjoint(s_val), "check and val grids overlap"
    d_dc = _torus_min_dist(k_dev, k_chk)
    d_dv = _torus_min_dist(k_dev, k_val)
    d_cv = _torus_min_dist(k_chk, k_val)
    assert d_dc > 1e-6, f"dev/check torus distance too small: {d_dc}"
    assert d_dv > 0.0, f"dev/val torus collision: {d_dv}"
    assert d_cv > 0.0, f"check/val torus collision: {d_cv}"
    return dict(dev_check=d_dc, dev_val=d_dv, check_val=d_cv)


def eval_ao_grid(ao, k):
    h, s = matrices(ao, k)
    pairs = [eigh(a, b) for a, b in zip(h, s)]
    energies = np.stack([p[0] for p in pairs])
    transform = adj(np.stack([p[1] for p in pairs])) @ s
    return k, h, s, energies, transform


def eval_ao_overlap_only(ao, k):
    _, s = matrices(ao, k)
    return s


def frame(phase, c):
    return (phase @ c.reshape(len(c), -1)).reshape(len(phase), *c.shape[1:])


def projected(b, energies):
    chol = np.linalg.cholesky(adj(b) @ b)
    inv = adj(np.linalg.inv(chol))
    q = b @ inv
    levels, vectors = np.linalg.eigh(adj(q) @ (energies[:, :, None] * q))
    return levels, q @ vectors, inv @ vectors


def rms(diff, target, ef):
    def calc(d):
        return float(1000.0 * np.sqrt(np.mean(d ** 2)))
    window = diff[np.abs(target - ef) <= 2.0]
    return [calc(diff), calc(window) if window.size else None]


def guard_from_b(b, n_total=None):
    n_tot = len(b) if n_total is None else n_total
    values, vectors = np.linalg.eigh(adj(b) @ b)
    if np.any(values <= 0):
        raise ValueError("Singular projected basis")
    violation = np.maximum(0.0, np.log(LAMBDA0 / values))
    scale = GUARD_SCALE / n_tot
    if not np.any(violation > 0):
        return 0.0, np.zeros_like(b)
    slope = -2.0 * scale * violation / values
    return float(scale * np.sum(violation ** 2)), ((b @ vectors) * slope[:, None, :]) @ adj(vectors)


def guard_from_c_s(c_k, s_ao, n_total=None):
    n_tot = len(c_k) if n_total is None else n_total
    sc = s_ao @ c_k
    sw = adj(c_k) @ sc
    sw = 0.5 * (sw + adj(sw))
    values, vectors = np.linalg.eigh(sw)
    if np.any(values <= 0):
        raise ValueError("Singular projected basis on check grid")
    violation = np.maximum(0.0, np.log(LAMBDA0 / values))
    scale = GUARD_SCALE / n_tot
    if not np.any(violation > 0):
        return 0.0, None, values[:, 0]
    slope = -2.0 * scale * violation / values
    active_k = np.any(violation > 0, axis=1)
    grad_c = np.zeros_like(c_k)
    sc_a = sc[active_k]
    v_a = vectors[active_k]
    sl_a = slope[active_k]
    grad_c[active_k] = ((sc_a @ v_a) * sl_a[:, None, :]) @ adj(v_a)
    return float(scale * np.sum(violation ** 2)), grad_c, values[:, 0]


def semicore_penalty(q, inv, offset, lam_sc):
    """Linear semi-core exclusion for Stage-1 warm-start: lam_sc * mean_k ||Q_k[:offset,:]||_F^2."""
    if offset <= 0 or lam_sc == 0.0:
        return 0.0, None
    q_sc = q[:, :offset, :]
    alpha = lam_sc / len(q)
    val = float(alpha * np.sum(np.abs(q_sc) ** 2))
    m_sc = adj(q_sc) @ q_sc
    res = -q @ m_sc
    res[:, :offset, :] += q_sc
    grad = alpha * (res @ adj(inv))
    return val, grad


def semicore_eigs(q, offset):
    """Eigenvalues (squared principal-angle cosines in [0, 1]) of M_sc = Q_k[:offset] Q_k[:offset]^H."""
    if offset <= 0:
        return np.zeros((len(q), 0), dtype=float), None
    q_sc = q[:, :offset, :]
    m = q_sc @ adj(q_sc)
    m = 0.5 * (m + adj(m))
    vals, vecs = np.linalg.eigh(m)
    return vals, vecs


def semicore_guard(q, inv, offset, lam_sc, tau_sc=TAU_SC):
    """Size-intensive spectral one-sided semi-core guard for Stage-2:
    lam_sc * mean_k sum_m max(0, lambda_m(Q_k[:offset] Q_k[:offset]^H) - tau_sc)^2.
    """
    if offset <= 0 or lam_sc == 0.0:
        return 0.0, None
    vals, vecs = semicore_eigs(q, offset)
    viol = np.maximum(0.0, vals - tau_sc)
    if not np.any(viol > 0):
        return 0.0, None
    scale = lam_sc / len(q)
    val = float(scale * np.sum(viol ** 2))
    act = np.any(viol > 0, axis=1)
    w_a = 2.0 * scale * viol[act]
    u_a = vecs[act]
    d_a = (u_a * w_a[:, None, :]) @ adj(u_a)
    q_a = q[act]
    q_sc_a = q_a[:, :offset, :]
    inv_a = inv[act]
    g_top = d_a @ q_sc_a
    res_a = -q_a @ (adj(q_sc_a) @ g_top)
    res_a[:, :offset, :] += g_top
    grad = np.zeros_like(q)
    grad[act] = res_a @ adj(inv_a)
    return val, grad


def energy_match_diff(levels, target):
    cost = np.abs(levels[:, None, :] - target[:, :, None])
    idx = np.stack([linear_sum_assignment(c)[1] for c in cost])
    return np.take_along_axis(levels, idx, axis=1) - target, idx


def score_r2(data, r, c, sl, ef):
    """Unified R2 scoring: primary = lowest-n eigenvalues; diagnostics = e_match, ov_match, ghosts, projections."""
    k, _, _, energies, transform = data
    b = transform @ frame(np.exp(2j * np.pi * k @ r.T), c)
    lam_min = float(np.linalg.eigvalsh(adj(b) @ b)[:, 0].min())
    levels, states, _ = projected(b, energies)
    target = energies[:, sl]
    n = target.shape[1]
    offset = sl.start or 0

    diff_low = levels[:, :n] - target
    rms_low = rms(diff_low, target, ef)

    diff_em, _ = energy_match_diff(levels, target)
    rms_em = rms(diff_em, target, ef)

    overlap = np.abs(states[:, sl]) ** 2
    idx_ov = np.stack([linear_sum_assignment(-p)[1] for p in overlap])
    diff_ov = np.take_along_axis(levels, idx_ov, axis=1) - target
    rms_ov = rms(diff_ov, target, ef)
    chosen = np.take_along_axis(overlap.sum(axis=1), idx_ov, axis=1)
    principal = np.linalg.svd(states[:, sl], compute_uv=False) ** 2

    # Wide ghost metric (spec +-0.5 eV)
    e_lo = target[:, 0:1] - 0.5
    e_hi = target[:, -1:] + 0.5
    in_win_05 = np.sum((levels >= e_lo) & (levels <= e_hi), axis=1)
    excess_05 = np.maximum(0, in_win_05 - n)
    below_05 = np.sum(levels < e_lo, axis=1)
    # Strict true-ghost metric (<= target[-1] - 0.05 eV exceeding n bands; B0 is strictly 0/576)
    strict_cnt = np.sum(levels <= (target[:, -1:] - 0.05), axis=1)
    excess_strict = np.maximum(0, strict_cnt - n)

    if offset > 0:
        chol = np.linalg.cholesky(adj(b) @ b)
        q = b @ adj(np.linalg.inv(chol))
        sc_eigs, _ = semicore_eigs(q, offset)
        sc_k = np.sum(sc_eigs, axis=1)
        sc_leak_mean = float(np.mean(sc_k))
        sc_leak_max = float(np.max(sc_k))
        sc_lmax_mean = float(np.mean(sc_eigs[:, -1]))
        sc_lmax_max = float(np.max(sc_eigs[:, -1]))
    else:
        sc_leak_mean = 0.0
        sc_leak_max = 0.0
        sc_lmax_mean = 0.0
        sc_lmax_max = 0.0

    return dict(
        rms_meV=rms_low,
        rms_e_match_meV=rms_em,
        rms_ov_match_meV=rms_ov,
        lambda_min=lam_min,
        ghost_strict_k=int(np.sum(excess_strict > 0)),
        ghost_strict_max=int(excess_strict.max()),
        ghost_in_win_05_max=int(excess_05.max()),
        ghost_in_win_05_k=int(np.sum(excess_05 > 0)),
        ghost_in_win_05_mean=float(np.mean(excess_05)),
        ghost_below_05_k=int(np.sum(below_05 > 0)),
        ghost_below_05_mean=float(np.mean(below_05)),
        semicore_leak_mean=sc_leak_mean,
        semicore_leak_max=sc_leak_max,
        semicore_lmax_mean=sc_lmax_mean,
        semicore_lmax_max=sc_lmax_max,
        band_projection_mean=overlap.sum(axis=2).mean(axis=0).tolist(),
        overlap_min=float(chosen.min()),
        overlap_median=float(np.median(chosen)),
        principal_min=float(principal.min()),
        principal_median=float(np.median(principal)),
    ), idx_ov


def capacity(material):
    src = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs" / material
    meta = json.loads((src / "run.json").read_text())
    nw = json.loads((src / "all_target/scdm_config.json").read_text())["num_wann"]
    n = meta["target_count"]
    if nw < n:
        raise ValueError(f"{material}: B0 has fewer orbitals than targets")
    return n, meta["target_offset"], nw


def block_counts(ao, r, c):
    counts = {}
    radius = 0.0
    for label, blocks in [("H", ao.h), ("S", ao.s)]:
        result = {}
        for i, left in zip(r, c):
            for j, right in zip(r, c):
                for t, block in zip(ao.r + j - i, left.T @ blocks @ right):
                    key = tuple(t)
                    result[key] = result.get(key, 0) + block
        nnz = {t: int(np.count_nonzero(np.abs(v) > 1e-10)) for t, v in result.items()}
        counts[label] = [sum(x > 0 for x in nnz.values()), sum(nnz.values())]
        if label == "H":
            radius = max(float(np.linalg.norm(ao.lat @ t)) for t, x in nnz.items() if x)
    return counts, radius
