"""E1e second stage. Run in a separate batch directory."""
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


def guard(b):
    """Return penalty and half the complex Euclidean gradient."""
    values, vectors = np.linalg.eigh(adj(b)@b)
    if np.any(values <= 0):
        raise ValueError('Singular projected basis')
    violation = np.maximum(0., np.log(1.e-3/values))
    scale = 1.e-3/len(b)
    slope = -2*scale*violation/values
    return scale*np.sum(violation**2), ((b@vectors)*slope[:, None, :])@adj(vectors)


def active_guard_check():
    b = np.array([[[1., .25j], [0., .015]]], dtype=complex)
    direction = np.array([[[.1j, .3], [.5j, .7]]])
    value, gradient = guard(b)
    analytic = 2*np.vdot(gradient, direction).real
    delta = 1.e-6
    numeric = (guard(b+delta*direction)[0]-guard(b-delta*direction)[0])/(2*delta)
    error = abs(numeric-analytic)/abs(analytic)
    if not (value > 0 and error <= .01):
        raise ValueError(f'Active guard derivative check failed: {error}')
    return error


def assign_bands(overlaps, previous=None):
    if previous is not None:
        indices = previous[..., None]
        np.put_along_axis(overlaps, indices,
                          np.take_along_axis(overlaps, indices, axis=2)+.05, axis=2)
    return np.stack([linear_sum_assignment(-p)[1] for p in overlaps])


def optimize(x, fixed, value, objective, select, dest, interval=0):
    history = deque([value], maxlen=1001)
    changes = []
    steps = 0
    last_check = -1
    pending = None

    def check(current, step):
        nonlocal last_check
        updated = select(current, fixed)
        swaps = (updated != fixed).sum(axis=1)
        changes.append(dict(step=step, changed_pairs=int(swaps.sum()), changed_k=int((swaps > 0).sum())))
        last_check = step
        return updated if swaps.any() else None

    def record(intermediate_result):
        nonlocal iteration, pending
        iteration += 1
        history.append(float(intermediate_result.fun))
        # A normal callback return preserves all L-BFGS correction vectors.
        if interval and iteration < 15000 and (iteration - segment_start) % interval == 0:
            pending = check(intermediate_result.x, iteration)
            if pending is not None:
                raise StopIteration

    while steps < 15000:
        iteration = segment_start = steps
        pending = None
        res = minimize(objective, x, args=(fixed,), jac=True, method='L-BFGS-B', callback=record,
                       options=dict(maxiter=15000-steps, maxfun=100000, ftol=1e-13, gtol=1e-6))
        x = res.x
        steps += res.nit
        if steps == 15000:
            break
        if pending is None:
            if not res.success:
                raise RuntimeError(res.message)
            if steps == last_check and res.nit:
                break
            pending = check(x, steps)
        if pending is None:
            break
        if res.nit == 0 and len(changes)>1 and changes[-2]['step']==steps:
            raise RuntimeError('Band reassignment stalled')
        fixed = pending
        np.savez(dest/'checkpoint.npz', x=x, steps=steps, fixed=fixed)
    return x, fixed, history, changes, steps, res


def endpoint(data, r, c, sl, ef, fixed):
    k, _, _, energies, transform = data
    b = transform @ frame(np.exp(2j*np.pi*k@r.T), c)
    levels, states, _ = projected(b, energies)
    fresh = assign_bands(abs(states[:, sl])**2)
    target = energies[:, sl]
    return dict(mismatched_k=int(np.any(fixed != fresh, axis=1).sum()),
                dev_fixed_meV=rms(np.take_along_axis(levels, fixed, axis=1)-target, target, ef)[0],
                dev_rematched_meV=rms(np.take_along_axis(levels, fresh, axis=1)-target, target, ef)[0])


def main():
    parser = argparse.ArgumentParser()
    for name, typ in [('material', str), ('extra', int), ('shell', int), ('weight', int),
                      ('seed', int), ('mu', float)]:
        parser.add_argument(name, type=typ)
    parser.add_argument('--interval', type=int, choices=(0, 1000, 5000))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--warm-dir', type=Path, help='directory containing fidelity fit folders')
    args = parser.parse_args()
    warm_dir = vars(args).pop('warm_dir')
    check_only = vars(args).pop('check_only')
    interval = vars(args).pop('interval')
    start = time.monotonic()
    base = Path(os.environ['AW_DATA'])
    old = base/'restart-e1c/batch-15000/fits'
    key = f'{args.material}-main-{args.extra}-{args.shell}-{args.weight}-{args.seed}-{args.mu}'
    first = old/(key.rsplit('-', 1)[0]+'-1.0-fidelity')
    if interval is not None:
        if args.seed >= 3:
            first = Path('warm/fits')/first.name
        key += f'-K{interval}'
    if warm_dir is not None:
        first = warm_dir/first.name
    dest = Path('fits')/key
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
    def select(x, previous=None):
        c = fit.normalized(x)[0]
        b = transform @ frame(fit.phase, c)
        _, states, _ = projected(b, energies)
        overlaps = abs(states[:, sl])**2
        return assign_bands(overlaps, previous)

    def objective(x, fixed):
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
        penalty, barrier_grad = guard(b)
        value += penalty
        grad += barrier_grad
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
    value, grad = objective(x, fixed)
    analytic = float(grad@direction)
    trials = []
    for delta in (1e-4, 1e-5, 1e-6):
        numeric = (objective(x+delta*direction, fixed)[0]-objective(x-delta*direction, fixed)[0])/(2*delta)
        trials.append(abs(numeric-analytic)/max(np.linalg.norm(grad), np.finfo(float).eps))
    error = min(trials)
    (dest/'direction_check.json').write_text(json.dumps(dict(relative_error=error, active_guard_error=active_guard_check(), trials=trials), allow_nan=False))
    if not error <= .01:
        raise ValueError(f'Full objective derivative check failed: {error}')
    if check_only:
        print(f'full={error:.4g} guard={active_guard_check():.4g}')
        return
    x, fixed, history, changes, steps, res = optimize(x, fixed, value, objective, select, dest, interval or 0)
    c = fit.normalized(x)[0]
    counts, radius = block_counts(ao, fit.r, c)
    folder = src/'all_target'
    model = Model(folder, mesh=json.loads((folder/'scdm_config.json').read_text())['kmesh'])
    keep = np.linalg.norm(model.r@ao.lat.T, axis=1)<=radius+1e-8
    model.r, model.h, model.s = model.r[keep], model.h[keep], model.s[keep]
    out = dict(parameters=vars(args), radius_A=radius, blocks_nnz=counts, final_steps=steps,
               hit_limit=steps>=15000, final_gradient_norm=float(np.linalg.norm(res.jac)),
               relative_loss_drop=(history[0]-history[-1])/max(abs(history[0]), np.finfo(float).eps),
               loss_window_steps=len(history)-1, reselections=changes, direction_error=error,
               fidelity_result=str(first), B0_nw=model.h.shape[-1], B0_same_nw=len(centers)==model.h.shape[-1])
    if interval is not None:
        out['interval'] = interval
        out.update(endpoint(data, fit.r, c, sl, ao.ef, fixed))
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
