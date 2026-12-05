"""Stage-2 R2 fit: 24x24 uniform dev grid + 48x48 active guard + one-sided semi-core guard."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import OptimizeResult, linear_sum_assignment, minimize

from e1 import Fit
from r2_core import (
    AO,
    LAMBDA0,
    Model,
    TAU_SC,
    adj,
    assert_grids_disjoint,
    block_counts,
    check_kpoints,
    dev_kpoints,
    energy_match_diff,
    eval_ao_grid,
    eval_ao_overlap_only,
    frame,
    guard_from_b,
    guard_from_c_s,
    projected,
    rms,
    score_r2,
    semicore_guard,
    val_kpoints,
)


STEP_LIMIT = 15000
MAX_WARN_PER_REFRESH = 64


def active_guard_check():
    b = np.array([[[1.0, 0.25j], [0.0, 0.015]]], dtype=complex)
    direction = np.array([[[0.1j, 0.3], [0.5j, 0.7]]])
    val, grad = guard_from_b(b)
    analytic = 2.0 * np.vdot(grad, direction).real
    delta = 1e-6
    num = (guard_from_b(b + delta * direction)[0] - guard_from_b(b - delta * direction)[0]) / (2.0 * delta)
    err = abs(num - analytic) / abs(analytic)
    if not (val > 0 and err <= 0.01):
        raise ValueError(f"Active guard_from_b derivative check failed: {err}")
    rng = np.random.default_rng(7)
    a = rng.normal(size=(2, 3, 3)) + 1j * rng.normal(size=(2, 3, 3))
    s_ao = adj(a) @ a + 0.5 * np.eye(3)[None, :, :]
    c_k = rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2))
    c_k[:, :, 1] = c_k[:, :, 0] + 0.01 * c_k[:, :, 1]
    d_c = rng.normal(size=c_k.shape) + 1j * rng.normal(size=c_k.shape)
    val2, grad2, _ = guard_from_c_s(c_k, s_ao)
    an2 = 2.0 * np.vdot(grad2, d_c).real
    num2 = (guard_from_c_s(c_k + delta * d_c, s_ao)[0] - guard_from_c_s(c_k - delta * d_c, s_ao)[0]) / (2.0 * delta)
    err2 = abs(num2 - an2) / abs(an2)
    if not (val2 > 0 and err2 <= 0.01):
        raise ValueError(f"Active guard_from_c_s derivative check failed: {err2}")
    return max(float(err), float(err2))


def active_semicore_check():
    rng = np.random.default_rng(11)
    b = rng.normal(size=(3, 8, 4)) + 1j * rng.normal(size=(3, 8, 4))
    # Scale semi-core rows so one eigenvalue is clearly > TAU_SC (0.08) and others < TAU_SC
    b[:, 0, :] *= 0.8
    b[:, 1, :] *= 0.1
    b[:, 2, :] *= 0.05
    d = rng.normal(size=b.shape) + 1j * rng.normal(size=b.shape)

    def eval_sc(bb):
        chol = np.linalg.cholesky(adj(bb) @ bb)
        inv = adj(np.linalg.inv(chol))
        q = bb @ inv
        return semicore_guard(q, inv, offset=3, lam_sc=10.0, tau_sc=TAU_SC)

    val, grad = eval_sc(b)
    analytic = 2.0 * np.vdot(grad, d).real
    delta = 1e-6
    num = (eval_sc(b + delta * d)[0] - eval_sc(b - delta * d)[0]) / (2.0 * delta)
    err = abs(num - analytic) / abs(analytic)
    if not (val > 0 and err <= 0.01):
        raise ValueError(f"Active semicore_guard derivative check failed: {err}")
    return float(err)


def assign_bands(overlaps, previous=None):
    if previous is not None:
        indices = previous[..., None]
        np.put_along_axis(
            overlaps,
            indices,
            np.take_along_axis(overlaps, indices, axis=2) + 0.05,
            axis=2,
        )
    return np.stack([linear_sum_assignment(-p)[1] for p in overlaps])


def optimize(x, fixed, value, objective, select, dest, interval=1000, refresh_guard=None, is_feasible=None):
    history = deque([value], maxlen=1001)
    changes = []
    guard_updates = []
    steps = 0
    last_check = -1
    pending_fixed = None
    pending_guard = False
    recent_iterates = deque(maxlen=32)
    initial_point = (np.array(x, dtype=float, copy=True), 0, fixed.copy())
    last_checkpoint = initial_point

    def evaluate_feasible(cand, cand_fixed):
        if cand is None or not np.all(np.isfinite(cand)):
            return None
        try:
            fval, gval = objective(cand, cand_fixed)
        except (np.linalg.LinAlgError, ValueError):
            return None
        if not (np.isfinite(fval) and np.all(np.isfinite(gval))):
            return None
        if is_feasible is not None:
            try:
                if not is_feasible(cand):
                    return None
            except (np.linalg.LinAlgError, ValueError):
                return None
        return float(fval), np.asarray(gval, dtype=float)

    def recover_last_feasible(primary_cand, primary_step, cur_fixed):
        candidates = []
        if primary_cand is not None:
            candidates.append((primary_cand, primary_step, cur_fixed))
        for rx, rstep in reversed(recent_iterates):
            candidates.append((rx, rstep, cur_fixed))
        candidates.append(last_checkpoint)
        candidates.append(initial_point)
        for cand, cand_step, cand_fixed in candidates:
            checked = evaluate_feasible(cand, cand_fixed)
            if checked is not None:
                fval, gval = checked
                return np.array(cand, dtype=float, copy=True), cand_fixed.copy(), int(cand_step), fval, gval
        raise RuntimeError("No feasible iterate found after abnormal optimizer termination")

    def check(current, step):
        nonlocal last_check
        updated = select(current, fixed)
        swaps = (updated != fixed).sum(axis=1)
        changes.append(dict(step=step, changed_pairs=int(swaps.sum()), changed_k=int((swaps > 0).sum())))
        last_check = step
        new_fixed = updated if swaps.any() else None
        g_added = 0
        if refresh_guard is not None:
            g_added = refresh_guard(current)
            guard_updates.append(dict(step=step, added=int(g_added)))
        return new_fixed, (g_added > 0)

    def record(intermediate_result):
        nonlocal iteration, pending_fixed, pending_guard
        iteration += 1
        fval = float(intermediate_result.fun)
        history.append(fval)
        if np.isfinite(fval) and np.all(np.isfinite(intermediate_result.x)):
            recent_iterates.append((np.array(intermediate_result.x, dtype=float, copy=True), iteration))
        if interval and iteration < STEP_LIMIT and (iteration - segment_start) % interval == 0:
            pending_fixed, pending_guard = check(intermediate_result.x, iteration)
            if pending_fixed is not None or pending_guard:
                raise StopIteration

    fit_status = "converged"
    res = None
    while steps < STEP_LIMIT:
        iteration = segment_start = steps
        pending_fixed = None
        pending_guard = False
        recent_iterates.clear()
        try:
            res = minimize(
                objective,
                x,
                args=(fixed,),
                jac=True,
                method="L-BFGS-B",
                callback=record,
                options=dict(maxiter=STEP_LIMIT - steps, maxfun=100000, ftol=1e-13, gtol=1e-6),
            )
        except (np.linalg.LinAlgError, ValueError) as exc:
            x, fixed, steps, kept_val, kept_jac = recover_last_feasible(None, steps, fixed)
            history.append(kept_val)
            fit_status = "abnormal_kept"
            res = OptimizeResult(
                x=x,
                fun=kept_val,
                jac=kept_jac,
                success=False,
                status=2,
                nit=0,
                message=f"ABNORMAL_EXCEPTION: {type(exc).__name__}: {exc}",
            )
            np.savez(dest / "checkpoint.npz", x=x, steps=steps, fixed=fixed)
            break
        x = res.x
        steps += res.nit
        if steps >= STEP_LIMIT:
            fit_status = "hit_limit"
            break
        if pending_fixed is None and not pending_guard:
            if not res.success:
                x, fixed, steps, kept_val, kept_jac = recover_last_feasible(res.x, steps, fixed)
                res.x = x
                res.fun = kept_val
                res.jac = kept_jac
                history.append(kept_val)
                fit_status = "abnormal_kept"
                np.savez(dest / "checkpoint.npz", x=x, steps=steps, fixed=fixed)
                break
            if steps == last_check and res.nit:
                fit_status = "converged"
                break
            pending_fixed, pending_guard = check(x, steps)
        if pending_fixed is None and not pending_guard:
            fit_status = "converged"
            break
        if res.nit == 0 and len(changes) > 1 and changes[-2]["step"] == steps and not pending_guard:
            x, fixed, steps, kept_val, kept_jac = recover_last_feasible(res.x, steps, fixed)
            res.x = x
            res.fun = kept_val
            res.jac = kept_jac
            history.append(kept_val)
            fit_status = "abnormal_kept"
            res.message = "ABNORMAL: Band reassignment stalled"
            np.savez(dest / "checkpoint.npz", x=x, steps=steps, fixed=fixed)
            break
        if pending_fixed is not None:
            fixed = pending_fixed
        last_checkpoint = (np.array(x, dtype=float, copy=True), int(steps), fixed.copy())
        np.savez(dest / "checkpoint.npz", x=x, steps=steps, fixed=fixed)
    res["fit_status"] = fit_status
    return x, fixed, history, changes, guard_updates, steps, res


def endpoint_diagnostics(data, r, c, sl, ef, fixed):
    k, _, _, energies, transform = data
    b = transform @ frame(np.exp(2j * np.pi * k @ r.T), c)
    levels, states, _ = projected(b, energies)
    fresh = assign_bands(np.abs(states[:, sl]) ** 2)
    target = energies[:, sl]
    return dict(
        mismatched_k=int(np.any(fixed != fresh, axis=1).sum()),
        dev_fixed_meV=rms(np.take_along_axis(levels, fixed, axis=1) - target, target, ef)[0],
        dev_rematched_meV=rms(np.take_along_axis(levels, fresh, axis=1) - target, target, ef)[0],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("material", type=str)
    parser.add_argument("extra", type=int)
    parser.add_argument("shell", type=int)
    parser.add_argument("weight", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("mu", type=float)
    parser.add_argument("--lam-sc", type=float, required=True)
    parser.add_argument("--interval", type=int, default=1000, choices=(0, 1000, 5000))
    parser.add_argument("--guard-mode", choices=("full", "active"), default="active")
    parser.add_argument("--warm-dir", type=Path, default=Path("warm/fits"))
    parser.add_argument("--out-dir", type=Path, default=Path("fits"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    start = time.monotonic()
    warm_key = f"{args.material}-warm-{args.extra}-{args.shell}-{args.seed}"
    warm_folder = args.warm_dir / warm_key
    key = (
        f"{args.material}-r2-{args.extra}-{args.shell}-{args.weight}"
        f"-{args.seed}-mu{args.mu:g}-sc{args.lam_sc:g}-K{args.interval}-{args.guard_mode}"
    )
    dest = args.out_dir / key
    dest.mkdir(parents=True, exist_ok=True)
    if not args.check_only and (dest / "result.json").exists() and (dest / "model.npz").exists():
        return

    src = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs" / args.material
    meta = json.loads((src / "run.json").read_text())
    ao = AO(meta["inputs"])
    n = meta["target_count"]
    offset = meta["target_offset"]
    sl = slice(offset, offset + n)

    k_dev = dev_kpoints(24)
    k_chk = check_kpoints(48, 24)
    k_val = val_kpoints()
    disjoint_info = assert_grids_disjoint(k_dev, k_chk, k_val)

    dev_data = eval_ao_grid(ao, k_dev)
    k, h, s, energies, transform = dev_data
    target = energies[:, sl]
    s_chk = eval_ao_overlap_only(ao, k_chk)

    warm_npz = warm_folder / ("initial.npz" if args.check_only and not (warm_folder / "model.npz").exists() else "model.npz")
    with np.load(warm_npz) as saved:
        centers, x = saved["centers"], saved["x"]
        fit = Fit(ao, centers, args.shell, k, h, s, target)
        assert np.array_equal(fit.r, saved["r"]) and np.allclose(fit.normalized(x)[0], saved["c"])

    phase_chk = np.exp(2j * np.pi * k_chk @ fit.r.T)
    n_guard_total = len(k_dev) + len(k_chk)
    weights = np.where(np.abs(target - ao.ef) <= 2.0, args.weight, 1.0)
    weights = weights / weights.sum()

    active_mask = np.zeros(len(k_chk), dtype=bool)
    if args.guard_mode == "full":
        active_mask[:] = True

    def scan_check_grid(x_cur):
        c_cur = fit.normalized(x_cur)[0]
        c_chk_all = frame(phase_chk, c_cur)
        sc_all = s_chk @ c_chk_all
        sw_all = adj(c_chk_all) @ sc_all
        sw_all = 0.5 * (sw_all + adj(sw_all))
        return np.linalg.eigvalsh(sw_all)[:, 0]

    def refresh_guard(x_cur):
        """Add all true violations (lam < LAMBDA0) plus at most 64 worst warning pts in [LAMBDA0, 2*LAMBDA0)."""
        lam_all = scan_check_grid(x_cur)
        viol = (lam_all < LAMBDA0) & (~active_mask)
        warn_idx = np.where((lam_all >= LAMBDA0) & (lam_all < 2.0 * LAMBDA0) & (~active_mask))[0]
        if len(warn_idx) > MAX_WARN_PER_REFRESH:
            order = np.argsort(lam_all[warn_idx])[:MAX_WARN_PER_REFRESH]
            warn_idx = warn_idx[order]
        added = int(viol.sum()) + int(len(warn_idx))
        if viol.any():
            active_mask[viol] = True
        if len(warn_idx) > 0:
            active_mask[warn_idx] = True
        return added

    if args.guard_mode == "active":
        refresh_guard(x)

    def select(x_cur, previous=None):
        c_cur = fit.normalized(x_cur)[0]
        b = transform @ frame(fit.phase, c_cur)
        _, states, _ = projected(b, energies)
        overlaps = np.abs(states[:, sl]) ** 2
        return assign_bands(overlaps, previous)

    def objective(x_cur, fixed):
        c, norms = fit.normalized(x_cur)
        b = transform @ frame(fit.phase, c)
        chol = np.linalg.cholesky(adj(b) @ b)
        inv = adj(np.linalg.inv(chol))
        q = b @ inv
        levels, vecs = np.linalg.eigh(adj(q) @ (energies[:, :, None] * q))
        e = np.take_along_axis(levels, fixed, axis=1)
        u = np.take_along_axis(vecs, fixed[:, None, :], axis=2)
        diff = e - target
        value = float(np.sum(weights * diff ** 2))
        grad = ((2.0 * weights * diff)[:, None, :] * (energies[:, :, None] - e[:, None, :]) * (q @ u)) @ adj(inv @ u)

        if args.mu != 0.0:
            coeff = adj(q[:, sl])
            o = np.sum(np.abs(coeff) ** 2, axis=1)
            scale = args.mu / o.size
            value -= float(scale * np.log(o).sum())
            miss = q @ coeff
            miss[:, sl] -= np.eye(n)
            grad += (miss * (scale / o)[:, None, :]) @ adj(inv @ coeff)

        sc_val, sc_grad = semicore_guard(q, inv, offset, args.lam_sc, tau_sc=TAU_SC)
        if sc_grad is not None:
            value += sc_val
            grad += sc_grad

        gd_val, gd_grad = guard_from_b(b, n_total=n_guard_total)
        value += gd_val
        grad += gd_grad

        gw = adj(transform) @ grad
        g = (2.0 * (adj(fit.phase) @ gw.reshape(len(k), -1)).real).reshape(c.shape)

        if args.guard_mode == "full":
            c_chk = frame(phase_chk, c)
            gc_val, gc_grad, _ = guard_from_c_s(c_chk, s_chk, n_total=n_guard_total)
            value += gc_val
            if gc_grad is not None:
                g += (2.0 * (adj(phase_chk) @ gc_grad.reshape(len(k_chk), -1)).real).reshape(c.shape)
        elif np.any(active_mask):
            p_act = phase_chk[active_mask]
            s_act = s_chk[active_mask]
            c_act = frame(p_act, c)
            gc_val, gc_grad, _ = guard_from_c_s(c_act, s_act, n_total=n_guard_total)
            value += gc_val
            if gc_grad is not None:
                g += (2.0 * (adj(p_act) @ gc_grad.reshape(len(p_act), -1)).real).reshape(c.shape)

        for j, gram in enumerate(fit.grams):
            mask = fit.mask[:, :, j]
            col, local = c[:, :, j][mask], g[:, :, j][mask]
            g[:, :, j][mask] = (local - (gram @ col) * (local @ col)) / norms[j]
        return value, g[fit.mask]

    fixed = select(x)
    direction = np.random.default_rng(30).normal(size=x.size)
    direction /= np.linalg.norm(direction)
    value0, grad0 = objective(x, fixed)
    analytic = float(grad0 @ direction)
    gnorm = max(float(np.linalg.norm(grad0)), np.finfo(float).eps)
    trials = []
    for delta in (1e-4, 1e-5, 1e-6):
        num = (objective(x + delta * direction, fixed)[0] - objective(x - delta * direction, fixed)[0]) / (2.0 * delta)
        trials.append(float(abs(num - analytic) / gnorm))
    error = min(trials)
    ag_err = active_guard_check()
    sc_err = active_semicore_check()
    (dest / "direction_check.json").write_text(
        json.dumps(
            dict(
                relative_error=error,
                active_guard_error=ag_err,
                active_semicore_error=sc_err,
                trials=trials,
                disjoint_min_dist=disjoint_info,
            ),
            allow_nan=False,
        )
    )
    if error > 0.01:
        raise ValueError(f"Full objective derivative check failed: {error}")
    if args.check_only:
        print(f"r2 {key}: full={error:.3e} guard={ag_err:.3e} sc={sc_err:.3e}", flush=True)
        return

    def is_feasible(x_cand):
        c_cand, norms_cand = fit.normalized(x_cand)
        if not (np.all(np.isfinite(c_cand)) and np.all(np.isfinite(norms_cand)) and np.all(norms_cand > 0.0)):
            return False
        return bool(scan_check_grid(x_cand).min() > 0.0)

    x, fixed, history, changes, guard_updates, steps, res = optimize(
        x,
        fixed,
        value0,
        objective,
        select,
        dest,
        interval=args.interval,
        refresh_guard=(refresh_guard if args.guard_mode == "active" else None),
        is_feasible=is_feasible,
    )

    c = fit.normalized(x)[0]
    counts, radius = block_counts(ao, fit.r, c)
    folder = src / "all_target"
    model = Model(folder, mesh=json.loads((folder / "scdm_config.json").read_text())["kmesh"])
    keep = np.linalg.norm(model.r @ ao.lat.T, axis=1) <= radius + 1e-8
    model.r, model.h, model.s = model.r[keep], model.h[keep], model.s[keep]

    val_data = eval_ao_grid(ao, k_val)
    check_lam_all = scan_check_grid(x)

    out = dict(
        parameters=dict(
            material=args.material,
            extra=args.extra,
            shell=args.shell,
            weight=args.weight,
            seed=args.seed,
            mu=args.mu,
            lam_sc=args.lam_sc,
            tau_sc=TAU_SC,
            interval=args.interval,
            guard_mode=args.guard_mode,
        ),
        radius_A=radius,
        blocks_nnz=counts,
        status=str(res.fit_status),
        optimizer_message=str(res.message),
        final_steps=int(steps),
        hit_limit=bool(steps >= STEP_LIMIT),
        final_gradient_norm=float(np.linalg.norm(res.jac)),
        relative_loss_drop=float((history[0] - history[-1]) / max(abs(history[0]), np.finfo(float).eps)),
        loss_window_steps=len(history) - 1,
        reselections=changes,
        guard_updates=guard_updates,
        active_check_count=int(active_mask.sum()),
        check_lambda_min=float(check_lam_all.min()),
        check_below_lambda0=int(np.sum(check_lam_all < LAMBDA0)),
        direction_error=error,
        warm_dir=str(warm_folder),
        B0_nw=int(model.h.shape[-1]),
        B0_same_nw=bool(len(centers) == model.h.shape[-1]),
        disjoint_min_dist=disjoint_info,
    )
    out.update(endpoint_diagnostics(dev_data, fit.r, c, sl, ao.ef, fixed))
    for name, pts in [("development", dev_data), ("validation", val_data)]:
        stats, _ = score_r2(pts, fit.r, c, sl, ao.ef)
        ref = pts[3][:, sl]
        b0_lev = model.bands(pts[0])
        stats["B0_meV"] = rms(b0_lev[:, :n] - ref, ref, ao.ef)
        stats["B0_e_match_meV"] = rms(energy_match_diff(b0_lev, ref)[0], ref, ao.ef)
        out[name] = stats

    np.savez(dest / "model.npz", x=x, centers=centers, c=c, r=fit.r, fixed=fixed)
    out["seconds"] = time.monotonic() - start
    tmp = dest / "result.tmp"
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(dest / "result.json")


if __name__ == "__main__":
    main()
