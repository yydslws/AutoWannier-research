"""Stage-1 fidelity warm-start on the 24x24 Gamma-centered uniform dev grid (with semi-core exclusion)."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import minimize

from e1 import Fit, matrices
from r2_core import (
    AO,
    adj,
    assert_grids_disjoint,
    check_kpoints,
    dev_kpoints,
    eval_ao_grid,
    frame,
    guard_from_b,
    semicore_penalty,
    val_kpoints,
)


STEP_LIMIT = 3000
WARM_LAM_SC = 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("material", type=str)
    parser.add_argument("extra", type=int)
    parser.add_argument("shell", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("warm/fits"))
    args = parser.parse_args()

    key = f"{args.material}-warm-{args.extra}-{args.shell}-{args.seed}"
    dest = args.out_dir / key
    dest.mkdir(parents=True, exist_ok=True)
    if not args.check_only and (dest / "result.json").exists() and (dest / "model.npz").exists():
        return

    start = time.monotonic()
    src = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs" / args.material
    meta = json.loads((src / "run.json").read_text())
    ao = AO(meta["inputs"])

    k_dev = dev_kpoints(24)
    k_chk = check_kpoints(48, 24)
    k_val = val_kpoints()
    assert_grids_disjoint(k_dev, k_chk, k_val)

    k, h, s, energies, transform = eval_ao_grid(ao, k_dev)
    offset = meta["target_offset"]
    n = meta["target_count"]
    sl = slice(offset, offset + n)
    nw = n + args.extra
    target = energies[:, sl]

    hg, sg = matrices(ao, np.zeros((1, 3)))
    guides = adj(eigh(hg[0], sg[0])[1][:, offset : offset + nw]) @ sg[0]
    centers = qr(guides, pivoting=True, mode="economic")[2][:nw]
    fit = Fit(ao, centers, args.shell, k, h, s, target)

    initial = np.zeros(fit.mask.shape)
    initial[np.where((fit.r == 0).all(axis=1))[0][0], centers, np.arange(nw)] = 1.0
    x = initial[fit.mask] + np.random.default_rng(args.seed).normal(0.0, 0.02, fit.mask.sum())

    def objective(x):
        c, norms = fit.normalized(x)
        b = transform @ frame(fit.phase, c)
        chol = np.linalg.cholesky(adj(b) @ b)
        inv = adj(np.linalg.inv(chol))
        q = b @ inv
        coeff = adj(q[:, sl])
        o = np.sum(np.abs(coeff) ** 2, axis=1) + np.finfo(float).tiny
        scale = 1.0 / o.size
        value = float(-scale * np.log(o).sum())
        miss = q @ coeff
        miss[:, sl] -= np.eye(n)
        grad = (miss * (scale / o)[:, None, :]) @ adj(inv @ coeff)
        sc_val, sc_grad = semicore_penalty(q, inv, offset, WARM_LAM_SC)
        if sc_grad is not None:
            value += sc_val
            grad += sc_grad
        g_val, g_grad = guard_from_b(b)
        value += g_val
        grad += g_grad
        gw = adj(transform) @ grad
        g = (2.0 * (adj(fit.phase) @ gw.reshape(len(k), -1)).real).reshape(c.shape)
        for j, gram in enumerate(fit.grams):
            mask = fit.mask[:, :, j]
            col, local = c[:, :, j][mask], g[:, :, j][mask]
            g[:, :, j][mask] = (local - (gram @ col) * (local @ col)) / norms[j]
        return value, g[fit.mask]

    direction = np.random.default_rng(30).normal(size=x.size)
    direction /= np.linalg.norm(direction)
    val0, g0 = objective(x)
    analytic = float(g0 @ direction)
    gnorm = max(float(np.linalg.norm(g0)), np.finfo(float).eps)
    trials = []
    for delta in (1e-4, 1e-5, 1e-6):
        num = (objective(x + delta * direction)[0] - objective(x - delta * direction)[0]) / (2.0 * delta)
        trials.append(float(abs(num - analytic) / gnorm))
    err = min(trials)
    (dest / "direction_check.json").write_text(json.dumps(dict(relative_error=err, trials=trials), allow_nan=False))
    if err > 0.01:
        raise ValueError(f"Warm-start directional derivative check failed: {err}")

    if args.check_only:
        np.savez(dest / "initial.npz", x=x, c=fit.normalized(x)[0], r=fit.r, centers=centers)
        print(f"warm {key} dir_err={err:.3e}", flush=True)
        return

    res = minimize(
        objective,
        x,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=STEP_LIMIT, maxfun=100000, ftol=1e-11, gtol=1e-6),
    )
    x = res.x
    c = fit.normalized(x)[0]
    np.savez(dest / "model.npz", x=x, c=c, r=fit.r, centers=centers)
    out = dict(
        parameters=dict(material=args.material, extra=args.extra, shell=args.shell, seed=args.seed, warm_lam_sc=WARM_LAM_SC),
        final_steps=int(res.nit),
        hit_limit=bool(res.nit >= STEP_LIMIT),
        final_loss=float(res.fun),
        final_gradient_norm=float(np.linalg.norm(res.jac)),
        direction_error=err,
        seconds=time.monotonic() - start,
    )
    tmp = dest / "result.tmp"
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(dest / "result.json")


if __name__ == "__main__":
    main()
