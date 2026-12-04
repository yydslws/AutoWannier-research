"""Finite-support E1c fits. All energies are in eV."""
from collections import deque
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import linear_sum_assignment, minimize

from e1 import Fit, matrices
from tools.evaluation import AO, Model


STEP_LIMIT = 15000


def adj(a):
    return a.conj().swapaxes(-1, -2)


def sample(ao, validation=False):
    rng = np.random.default_rng(6120403 if validation else 6120401)
    k = rng.random((512, 3))
    k[:, 2] = 0
    if validation:
        # Store one fractional coordinate on the centered torus at an odd
        # multiple of 2^-54. Every possible original RNG coordinate is an
        # even multiple, including its periodic images.
        axis = rng.integers(2, size=len(k))
        for i, j in enumerate(axis):
            if k[i, j] >= .5:
                # Uniform coverage of the full zone via a symmetry-equivalent
                # negative fractional coordinate in the upper half.
                k[i, j] -= 1.
            k[i, j] += 2.**-54
        assert np.all((k[np.arange(len(k)), axis] * 2.**53) % 1 == .5)
    h, s = matrices(ao, k)
    pairs = [eigh(a, b) for a, b in zip(h, s)]
    energies = np.stack([p[0] for p in pairs])
    transform = adj(np.stack([p[1] for p in pairs])) @ s
    return k, h, s, energies, transform


def frame(phase, c):
    return (phase @ c.reshape(len(c), -1)).reshape(len(phase), *c.shape[1:])


def projected(b, energies):
    chol = np.linalg.cholesky(adj(b) @ b)
    q = b @ adj(np.linalg.inv(chol))
    levels, vectors = np.linalg.eigh(adj(q) @ (energies[:, :, None] * q))
    return levels, q @ vectors, adj(np.linalg.inv(chol)) @ vectors


def rms(diff, target, ef):
    def calc(d):
        return float(1000*np.sqrt(np.mean(d**2)))
    window = diff[abs(target-ef) <= 2]
    return [calc(diff), calc(window) if window.size else None]


def score(data, r, c, target_slice, ef):
    k, _, _, energies, transform = data
    b = transform @ frame(np.exp(2j*np.pi*k@r.T), c)
    levels, states, _ = projected(b, energies)
    overlap = abs(states[:, target_slice])**2
    idx = np.stack([linear_sum_assignment(-p)[1] for p in overlap])
    target = energies[:, target_slice]
    diff = np.take_along_axis(levels, idx, axis=1)-target
    chosen = np.take_along_axis(overlap.sum(axis=1), idx, axis=1)
    principal = np.linalg.svd(states[:, target_slice], compute_uv=False)**2
    return dict(rms_meV=rms(diff, target, ef), band_projection_mean=overlap.sum(axis=2).mean(axis=0).tolist(),
                overlap_min=float(chosen.min()),
                overlap_median=float(np.median(chosen)), first_band_mean=float(chosen[:, 0].mean()),
                principal_min=float(principal.min()), principal_median=float(np.median(principal))), idx


def block_counts(ao, r, c):
    counts = {}
    radius = 0.
    for label, blocks in [('H', ao.h), ('S', ao.s)]:
        result = {}
        for i, left in zip(r, c):
            for j, right in zip(r, c):
                for t, block in zip(ao.r+j-i, left.T @ blocks @ right):
                    key = tuple(t)
                    result[key] = result.get(key, 0) + block
        nnz = {t: int(np.count_nonzero(abs(v)>1e-10)) for t, v in result.items()}
        counts[label] = [sum(x>0 for x in nnz.values()), sum(nnz.values())]
        if label == 'H':
            radius = max(np.linalg.norm(ao.lat@t) for t, x in nnz.items() if x)
    return counts, radius


def main():
    parser = argparse.ArgumentParser()
    for key, typ in [('material', str), ('arm', str), ('extra', int), ('shell', int),
                     ('weight', int), ('seed', int), ('mu', float)]:
        parser.add_argument(key, type=typ)
    parser.add_argument('--stage', choices=['fidelity', 'cold', 'warm'])
    parser.add_argument('--extend-to', type=int)
    parser.add_argument('--check-only', action='store_true', help='save the checked initial model for preflight')
    args = parser.parse_args()
    check_only = vars(args).pop('check_only')
    extend_to = vars(args).pop('extend_to')
    limit = extend_to or STEP_LIMIT
    args.stage = args.stage or ('warm' if args.arm == 'main' else 'control')
    directory = Path('fits') / '-'.join(map(str, vars(args).values()))
    source_directory = directory
    if extend_to:
        if args.stage != 'warm' or extend_to <= STEP_LIMIT:
            parser.error('--extend-to requires a completed warm fit and a higher limit')
        directory = directory.with_name(directory.name + f'-probe-{extend_to}')
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'result.json').exists():
        return
    if args.stage in ('warm', 'control'):
        first = source_directory.with_name(source_directory.name.rsplit('-', 1)[0] + '-fidelity')
        if not (first/'result.json').exists():
            subprocess.run([sys.executable, __file__, *sys.argv[1:8], '--stage', 'fidelity'], check=True)
    start = time.monotonic()
    src = Path(os.environ['AW_DATA'])/'l7-dual-36mat-20261201/runs'/args.material
    meta = json.loads((src/'run.json').read_text())
    ao = AO(meta['inputs'])
    data = sample(ao)
    k, h, s, energies, transform = data
    offset = meta['target_offset'] if args.arm == 'main' else 0
    end = meta['target_offset'] + meta['target_count']
    sl = slice(offset, end)
    n = end-offset
    nw = n+args.extra
    target = energies[:, sl]
    hg, sg = matrices(ao, np.zeros((1, 3)))
    guides = adj(eigh(hg[0], sg[0])[1][:, offset:offset+nw]) @ sg[0]
    centers = qr(guides, pivoting=True, mode='economic')[2][:nw]
    fit = Fit(ao, centers, args.shell, k, h, s, target)
    initial = np.zeros(fit.mask.shape)
    initial[np.where((fit.r==0).all(axis=1))[0][0], centers, np.arange(nw)] = 1
    x = initial[fit.mask] + np.random.default_rng(args.seed).normal(0, .02, fit.mask.sum())
    if args.stage in ('warm', 'control'):
        with np.load(first/'model.npz') as model:
            x = model['x'].copy()
    weights = np.where(abs(target-ao.ef)<=2, args.weight, 1)
    weights = weights/weights.sum()
    identity = np.eye(energies.shape[1])[:, sl]
    # In the S-orthonormal AO eigenbasis this is the squared dual-metric
    # residual of each projected target eigenvector.
    factors = (energies[:, :, None]-target[:, None, :])**2 * weights[:, None, :]
    def amplitudes(x):
        c, norms = fit.normalized(x)
        return c, norms, transform @ frame(fit.phase, c)

    def select(x, previous=None):
        _, _, b = amplitudes(x)
        _, states, _ = projected(b, energies)
        rank = (abs(states[:, sl])**2).sum(axis=1)
        if previous is not None:
            np.put_along_axis(rank, previous, np.take_along_axis(rank, previous, axis=1)+.05, axis=1)
        return np.sort(np.argsort(-rank, kind='stable')[:, :n], axis=1)

    fixed = select(x) if args.arm == 'control' else np.empty((0, 0), dtype=int)
    def objective(x, component="total"):
        c, norms, b = amplitudes(x)
        metric = adj(b)@b
        if args.stage == 'fidelity' or args.arm == 'main':
            pinv = np.linalg.solve(metric, adj(b))
            coeff = pinv[:, :, sl]
            y = b @ coeff
            miss = y-identity
            # o = ||P u||^2. Use the same positive guard in the
            # denominator and logarithm, including their derivatives.
            o = np.sum(abs(y)**2, axis=1) + np.finfo(float).tiny
            scale = (1.0 if args.stage == 'fidelity' else args.mu) / o.size
            value = -scale * np.log(o).sum()
            z = -y * (scale/o)[:, None, :]
            if args.stage != 'fidelity':
                numerator = (factors * abs(y)**2).sum(axis=1)
                ratio = numerator / o
                value += ratio.sum()
                z += (factors-ratio[:, None, :]) * (y/o[:, None, :])
            grad = (z-b@(pinv@z))@adj(coeff) - miss@adj(pinv@z)
        else:
            levels, states, vectors = projected(b, energies)
            e = np.take_along_axis(levels, fixed, axis=1)
            v = np.take_along_axis(vectors, fixed[:, None, :], axis=2)
            states = np.take_along_axis(states, fixed[:, None, :], axis=2)
            diff = e-target
            value = (weights*diff**2).sum()
            grad = ((2*weights*diff)[:, None, :]*(energies[:, :, None]-e[:, None, :])*states)@adj(v)
        if component == "barrier":
            value = 0.
            grad = np.zeros_like(grad)
        if component != "main":
            vals, vecs = np.linalg.eigh(metric)
            i = np.argmin(vals[:, 0])
            vec = vecs[i, :, :1]
            value -= 1e-5*np.log(vals[i, 0])
            grad[i] -= 1e-5*(b[i]@vec@adj(vec))/vals[i, 0]
        gw = adj(transform)@grad
        g = (2*(adj(fit.phase)@gw.reshape(len(k), -1)).real).reshape(c.shape)
        for j, gram in enumerate(fit.grams):
            mask = fit.mask[:, :, j]
            col = c[:, :, j][mask]
            local = g[:, :, j][mask]
            g[:, :, j][mask] = (local-(gram@col)*(local@col))/norms[j]
        return value, g[fit.mask]

    checkpoint = directory/'checkpoint.npz'
    cycle = steps = 0
    elapsed = 0.
    history = deque(maxlen=1001)
    if extend_to:
        parent = json.loads((source_directory/'result.json').read_text())
        steps = parent['final_steps']
        if steps != STEP_LIMIT:
            raise ValueError('Expected a step-limited parent fit')
        with np.load(source_directory/'model.npz') as model:
            x = model['x'].copy()
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            x, fixed = saved['x'], saved['fixed']
            cycle, steps = int(saved['cycle']), int(saved['steps'])
            elapsed = float(saved['seconds'])
            if 'loss_history' in saved:
                history.extend(saved['loss_history'])
    def save(current):
        tmp = directory/'next.npz'
        np.savez(tmp, x=current, fixed=fixed, cycle=cycle, steps=steps,
                 loss_history=list(history), seconds=elapsed+time.monotonic()-start)
        tmp.replace(checkpoint)
    def record(intermediate_result):
        nonlocal steps
        steps += 1
        history.append(float(intermediate_result.fun))
        if steps < limit and (steps % 25 == 0 or steps == limit - 1):
            save(intermediate_result.x)

    check_path = directory/'direction_check.json'
    if not checkpoint.exists() or not check_path.exists():
        direction = np.random.default_rng(30).normal(size=x.size)
        direction /= np.linalg.norm(direction)
        def directional_check(component):
            value, g = objective(x, component)
            analytic = float(g@direction)
            grad_norm = float(np.linalg.norm(g))
            trials = []
            for h in (1e-4, 1e-5, 1e-6):
                plus = objective(x+h*direction, component)[0]
                minus = objective(x-h*direction, component)[0]
                fd = (plus-minus)/(2*h)
                error = abs(fd-analytic)/max(grad_norm, np.finfo(float).eps)
                trials.append(dict(h=h, numeric=float(fd), relative_error=float(error)))
            best = min(trials, key=lambda item: item['relative_error'])
            return value, dict(analytic=analytic, grad_norm=grad_norm, trials=trials, best=best)

        main_value, check = directional_check("main")
        barrier_value, check["barrier"] = directional_check("barrier")
        check.update(step=steps, checked_component="main")
        best = check["best"]
        value = main_value + barrier_value
        check_path.write_text(json.dumps(check, allow_nan=False))
        if best['relative_error'] > .01:
            raise ValueError(f'Directional derivative check failed: {best}')
        if not history:
            history.append(float(value))
    else:
        check = json.loads(check_path.read_text())
    if check_only:
        np.savez(directory/'initial.npz', x=x, c=fit.normalized(x)[0], r=fit.r, centers=centers)
        return
    while True:
        res = minimize(objective, x, jac=True, method='L-BFGS-B', callback=record,
                       options=dict(maxiter=limit-steps, maxfun=100000, ftol=1e-13, gtol=1e-6))
        x = res.x
        if args.stage != 'control':
            break
        updated = select(x, fixed)
        changed = np.any(updated!=fixed, axis=1).mean()
        if changed < .01 or cycle+1 == 20 or steps >= limit:
            break
        fixed = updated
        cycle += 1
        save(x)
    c = fit.normalized(x)[0]
    counts, radius = block_counts(ao, fit.r, c)
    out = dict(parameters=vars(args), blocks_nnz=counts, radius_A=radius,
               outer_cycles=cycle+1 if args.stage=='control' else 0,
               final_steps=steps, hit_limit=steps>=limit, optimizer=str(res.message))
    span = len(history)-1
    out.update(step_limit=limit, direction_check=check, final_gradient_norm=float(np.linalg.norm(res.jac)),
               loss_window_steps=span, relative_loss_drop=(history[0]-history[-1]) /
               max(abs(history[0]), np.finfo(float).eps) if span > 0 else None)
    if extend_to:
        out['continued_from'] = str(source_directory/'result.json')
    indices = dict(final_optimized_selection=fixed)
    folder = src/'all_target'
    baseline = Model(folder, mesh=json.loads((folder/'scdm_config.json').read_text())['kmesh'])
    baseline_nw = baseline.h.shape[-1]
    out.update(B0_nw=baseline_nw, B0_same_nw=baseline_nw == nw)
    common = slice(meta['target_offset'], end)
    if args.stage in ('warm', 'control'):
        out['fidelity_result'] = str(first/'result.json')
    keep = np.linalg.norm(baseline.r@ao.lat.T, axis=1)<=radius+1e-8
    baseline.r, baseline.h, baseline.s = baseline.r[keep], baseline.h[keep], baseline.s[keep]
    for name, points in [('development', data), ('validation', sample(ao, True))]:
        stats, indices[name] = score(points, fit.r, c, sl, ao.ef)
        ref = points[3][:, common]
        b0 = rms(baseline.bands(points[0])[:, :ref.shape[1]]-ref, ref, ao.ef)
        stats['B0_original_targets_meV'] = b0
        stats['B0_meV'] = b0 if offset == common.start else None
        if offset != meta['target_offset']:
            # Report original eight targets separately for cross-arm comparisons.
            stats['original_targets'], indices[name+'_original'] = score(
                points, fit.r, c, common, ao.ef)
        out[name] = stats
    np.savez(directory/'model.npz', x=x, c=c, r=fit.r, centers=centers, **indices)
    out['seconds'] = elapsed+time.monotonic()-start
    tmp = directory/'result.tmp'
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False))
    tmp.replace(directory/'result.json')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
