"""E1d second stage. Run in a separate batch directory."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from e1 import Fit
from e1c_fit import AO, Model, adj, block_counts, frame, projected, rms, sample, score


def main():
    parser = argparse.ArgumentParser()
    for name, typ in [('material', str), ('extra', int), ('shell', int), ('weight', int),
                      ('seed', int), ('mu', float), ('epsilon', float)]:
        parser.add_argument(name, type=typ)
    args = parser.parse_args()
    start = time.monotonic()
    base = Path(os.environ['AW_DATA'])
    old = base/'restart-e1c/batch-15000/fits'
    key = f'{args.material}-main-{args.extra}-{args.shell}-{args.weight}-{args.seed}-{args.mu}'
    first = old/(key+'-fidelity')
    dest = Path('fits')/(key+f'-{args.epsilon}')
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'result.json').exists():
        return
    src = base/'l7-dual-36mat-20261201/runs'/args.material
    meta = json.loads((src/'run.json').read_text())
    ao = AO(meta['inputs'])
    data = sample(ao)
    k, h, s, energies, transform = data
    n = meta['target_count']
    sl = slice(meta['target_offset'], meta['target_offset']+n)
    target = energies[:, sl]
    with np.load(first/'model.npz') as saved:
        centers, x = saved['centers'], saved['x']
        fit = Fit(ao, centers, args.shell, k, h, s, target)
        assert np.array_equal(fit.r, saved['r']) and np.allclose(fit.normalized(x)[0], saved['c'])
    weights = np.where(abs(target-ao.ef)<=2, args.weight, 1)
    weights = weights/weights.sum()
    def select(x):
        c = fit.normalized(x)[0]
        b = transform @ frame(fit.phase, c)
        _, states, _ = projected(b, energies)
        return np.stack([linear_sum_assignment(-p)[1] for p in abs(states[:, sl])**2])

    def objective(x):
        c, norms = fit.normalized(x)
        b = transform @ frame(fit.phase, c)
        chol = np.linalg.cholesky(adj(b)@b)
        inv = adj(np.linalg.inv(chol))
        q = b@inv
        levels, vecs = np.linalg.eigh(adj(q)@(energies[:, :, None]*q))
        e = np.take_along_axis(levels, fixed, axis=1)
        u = np.take_along_axis(vecs, fixed[:, None, :], axis=2)
        diff = e-target
        value = np.sum(weights*diff**2)
        grad = ((2*weights*diff)[:, None, :]*(energies[:, :, None]-e[:, None, :])*(q@u))@adj(inv@u)
        coeff = adj(q[:, sl])
        o = np.sum(abs(coeff)**2, axis=1)
        scale = args.mu/o.size
        value -= scale*np.log(o).sum()
        miss = q@coeff
        miss[:, sl] -= np.eye(n)
        grad += (miss*(scale/o)[:, None, :])@adj(inv@coeff)
        barrier = args.epsilon/len(k)
        value -= 2*barrier*np.log(np.diagonal(chol, axis1=1, axis2=2).real).sum()
        grad -= barrier*q@adj(inv)
        gw = adj(transform)@grad
        g = (2*(adj(fit.phase)@gw.reshape(len(k), -1)).real).reshape(c.shape)
        for j, gram in enumerate(fit.grams):
            mask = fit.mask[:, :, j]
            col, local = c[:, :, j][mask], g[:, :, j][mask]
            g[:, :, j][mask] = (local-(gram@col)*(local@col))/norms[j]
        return value, g[fit.mask]

    fixed = select(x)
    direction = np.random.default_rng(30).normal(size=x.size)
    direction /= np.linalg.norm(direction)
    value, grad = objective(x)
    analytic = float(grad@direction)
    trials = []
    for delta in (1e-4, 1e-5, 1e-6):
        numeric = (objective(x+delta*direction)[0]-objective(x-delta*direction)[0])/(2*delta)
        trials.append(abs(numeric-analytic)/max(np.linalg.norm(grad), np.finfo(float).eps))
    error = min(trials)
    (dest/'direction_check.json').write_text(json.dumps(dict(relative_error=error, trials=trials), allow_nan=False))
    if not error <= .01:
        raise ValueError(f'Full objective derivative check failed: {error}')
    history = deque([value], maxlen=1001)
    changes = []
    steps = 0
    def record(intermediate_result):
        history.append(float(intermediate_result.fun))
    while steps < 15000:
        res = minimize(objective, x, jac=True, method='L-BFGS-B', callback=record,
                       options=dict(maxiter=1000, maxfun=100000, ftol=1e-13, gtol=1e-6))
        x = res.x
        steps += res.nit
        if not res.success and res.nit < 1000:
            raise RuntimeError(res.message)
        if steps == 15000:
            break
        updated = select(x)
        swaps = (updated!=fixed).sum(axis=1)
        changes.append(dict(step=steps, changed_pairs=int(swaps.sum()), changed_k=int((swaps>0).sum())))
        fixed = updated
        if res.nit < 1000 and not swaps.any():
            break
        if res.nit == 0 and len(changes)>1 and changes[-2]['step']==steps:
            raise RuntimeError('Band reassignment stalled')
        np.savez(dest/'checkpoint.npz', x=x, steps=steps, fixed=fixed)
    c = fit.normalized(x)[0]
    counts, radius = block_counts(ao, fit.r, c)
    folder = src/'all_target'
    model = Model(folder, mesh=json.loads((folder/'scdm_config.json').read_text())['kmesh'])
    keep = np.linalg.norm(model.r@ao.lat.T, axis=1)<=radius+1e-8
    model.r, model.h, model.s = model.r[keep], model.h[keep], model.s[keep]
    out = dict(parameters=vars(args), radius_A=radius, blocks_nnz=counts, final_steps=steps,
               hit_limit=steps==15000, final_gradient_norm=float(np.linalg.norm(res.jac)),
               relative_loss_drop=(history[0]-history[-1])/max(abs(history[0]), np.finfo(float).eps),
               loss_window_steps=len(history)-1, reselections=changes, direction_error=error,
               fidelity_result=str(first), B0_nw=model.h.shape[-1], B0_same_nw=len(centers)==model.h.shape[-1])
    for name, points in [('development', data), ('validation', sample(ao, True))]:
        stats, _ = score(points, fit.r, c, sl, ao.ef)
        b = points[4]@frame(np.exp(2j*np.pi*points[0]@fit.r.T), c)
        stats['lambda_min'] = float(np.linalg.eigvalsh(adj(b)@b)[:, 0].min())
        ref = points[3][:, sl]
        stats['B0_meV'] = rms(model.bands(points[0])[:, :n]-ref, ref, ao.ef)
        out[name] = stats
    np.savez(dest/'model.npz', x=x, centers=centers, c=c, r=fit.r, fixed=fixed)
    out['seconds'] = time.monotonic()-start
    tmp = dest/'result.tmp'
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(dest/'result.json')


if __name__ == '__main__':
    main()
