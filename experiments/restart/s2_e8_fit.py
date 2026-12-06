"""E8 constrained short-range fits. Shards share global normalization constants."""
import numpy as np
from scipy.optimize import minimize
from e5b_core import FixedHFitter
from s2_e5b_final import BAND_SCALE, J2JointFitter, J2_RIDGE_A, _proj_loss_and_grad
from r2_core import adj


def chunks(n, workers):
    return np.array_split(np.arange(n), min(n, workers))


def pref_slice(pref, ids):
    sub = {k: v[ids] for k, v in pref.items() if k != "proj_const"}
    sub["proj_const"] = np.trace(sub["W_same"], axis1=1, axis2=2).sum()
    return sub


def minimize_sum(terms, x0, pool, iterations, fast):
    def objective(x):
        vals = pool.map(lambda fn: fn(x), terms) if len(terms) > 1 else [terms[0](x)]
        loss = 0.
        gradient = np.zeros_like(x)
        for v, g in vals:
            loss += v
            gradient += g
        return loss, gradient
    result = minimize(objective, x0, jac=True, method="L-BFGS-B",
                      options=dict(maxiter=iterations, maxfun=100000, ftol=1e-10 if fast else 1e-13, gtol=1e-7))
    if not np.isfinite(result.fun) or result.fun >= 1e12:
        raise ValueError(f"Invalid fit: {result.message}, objective={result.fun}")
    return result


def fit_h(r, h, k, truth, pref, basis, lam, pool, workers, lin_warm):
    n = truth["e_target"].shape[1]
    def make_term(ids, linear):
        p = pref_slice(pref, ids)
        w = p["weights"]
        phase = np.exp(2j * np.pi * k[ids] @ r.T)
        target = truth["e_target"][ids]
        ref = p["Ef"]
        dif = ref[:, :, None] - ref[:, None, :]
        cross = p["active_diff"] & (abs(dif) >= 1e-4)
        ww = np.diagonal(p["W_same"], axis1=1, axis2=2)
        metric = np.divide(ww[:, :, None] + np.zeros_like(dif), dif**2,
                           out=np.zeros_like(dif), where=cross)
        def term(x):
            hr = basis.unpack(x)
            hk = (phase @ hr.reshape(len(r), -1)).reshape(len(ids), *hr.shape[1:])
            if linear:
                u = p["Vf"]
                m = adj(u) @ hk @ u
                de = np.diagonal(m, axis1=1, axis2=2).real[:, :n] - target
                loss_p = np.sum(metric * abs(m)**2)
                grad = lam * (metric + metric.swapaxes(1, 2)) * m
            else:
                e, u = np.linalg.eigh(hk)
                de = e[:, :n] - target
                loss_p, grad = _proj_loss_and_grad(e, u, p)
                if loss_p is None:
                    return 1e12, np.zeros_like(x)
                grad *= lam
            grad[:, np.arange(n), np.arange(n)] += 2 * w * de
            gk = u @ grad @ adj(u)
            gr = (phase.conj().T @ gk.reshape(len(ids), -1)).reshape(hr.shape)
            return BAND_SCALE*(np.sum(w * de**2) + lam*loss_p), BAND_SCALE*basis.gradient(gr)
        return term
    groups = chunks(len(k), workers)
    x = basis.pack(h)
    if lin_warm:
        warm = minimize_sum([make_term(i, True) for i in groups], x, pool, 100, True)
        x = warm.x
    exact = minimize_sum([make_term(i, False) for i in groups], x, pool, 300 if lin_warm else 3000, lin_warm)
    return basis.unpack(exact.x), exact


def fit_geometry(r, lat, h, a, k, t, pref, occ, hb, ab, zero, lam, pool, workers, fast, joint, trs):
    groups = chunks(len(k), 1 if trs else workers)
    offsets = np.r_[0, np.cumsum([2*len(v) for v in t["specs"]])]
    def build(ids):
        sub = {key: t[key][ids] for key in ("e_target", "omega_occ", "omega_valid")}
        sub["specs"] = [t["specs"][i] for i in ids]
        sub["opt_ref_flat"] = t["opt_ref_flat"][offsets[ids[0]]:offsets[ids[-1]+1]]
        if joint:
            f = J2JointFitter(r, lat, k[ids], sub, pref_slice(pref, ids), occ, a,
                              is_graphene=zero, h_basis=hb, a_basis=ab)
        else:
            f = FixedHFitter(r, lat, h, k[ids], sub, occ, ab, a, omega_zero=zero)
            if fast:
                f.restrict_optical_window()
            if trs:
                keys = {tuple(np.round(v % 1, 9) % 1): j for j, v in enumerate(k)}
                f.trs_partner = np.array([keys[tuple(np.round(-v % 1, 9) % 1)] for v in k])
        return f
    fitters = list(pool.map(build, groups))
    valid = t["omega_valid"]
    denom = max(1, valid.sum()) if zero else max(1e-12, np.sum(t["omega_occ"][valid]**2))
    for f in fitters:
        f.opt_denom = max(1e-12, np.sum(t["opt_ref_flat"]**2))
        f.omega_denom = denom
    first = fitters[0]
    ridge = J2_RIDGE_A / len(groups)
    if joint:
        terms = [lambda x, f=f: f.loss_and_grad(x, lam, ridge_a=ridge) for f in fitters]
        result = minimize_sum(terms, first.pack(h, a), pool, 1500, fast)
        return *first.unpack(result.x), result
    terms = [lambda x, f=f: f.loss_and_grad(x, ridge) for f in fitters]
    result = minimize_sum(terms, first.pack_A(a), pool, 1500, fast)
    return h, first.unpack_A(result.x), result
