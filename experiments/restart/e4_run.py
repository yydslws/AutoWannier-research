"""Run one direct fit and retain the development-selected model per arm."""
import argparse
import csv
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigvalsh

from iwf import iwf
from e4_direct import fit_direct, fourier
from r2_core import AO, Model, capacity, check_kpoints, dev_kpoints, matrices, rms, val_kpoints


def references(ao, grid, offset, n):
    h, s = matrices(ao, grid)
    return np.array([eigvalsh(a, b, subset_by_index=(offset, offset+n-1))
                     for a, b in zip(h, s)])


def score(r, h, s, grid, target, ef):
    phase = np.exp(2j * np.pi * grid @ r.T)
    levels = np.array([eigvalsh(a, b) for a, b in zip(fourier(phase, h), fourier(phase, s))])
    n = target.shape[1]
    ghost = ((levels <= target[:, -1:] - .05).sum(axis=1) > n).sum()
    return dict(rms=rms(levels[:, :n] - target, target, ef), ghost=int(ghost))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("material")
    p.add_argument("shell", type=int)
    p.add_argument("arm", choices=["C1o", "C1n", "C2"])
    p.add_argument("seed", type=int)
    args = p.parse_args()
    root = Path(os.environ["AW_DATA"])
    old = root / "restart-e3"
    material = args.material
    row = next(v for v in csv.DictReader((old/"dev8_summary.csv").open())
               if v["material"] == material and int(v["shell"]) == args.shell)
    n, offset, nw = capacity(material)
    folder = next((old/"fits").glob(f"{material}-r2-{nw-n}-{args.shell}-4-{row['picked_seed']}-mu{float(row['picked_mu']):g}-sc1-K1000-active"))
    d1 = json.loads((folder/"result.json").read_text())
    src = root/"l7-dual-36mat-20261201/runs"/material
    ao = AO(json.loads((src/"run.json").read_text())["inputs"])
    base = src/"all_target"
    model = Model(base, mesh=json.loads((base/"scdm_config.json").read_text())["kmesh"])
    keep = np.linalg.norm(model.r @ ao.lat.T, axis=1) <= d1["radius_A"] + 1e-8
    r, h, s = model.r[keep], model.h[keep], model.s[keep]
    dev = dev_kpoints()
    target = references(ao, dev, offset, n)
    b0 = score(r, h, s, dev, target, ao.ef)
    assert np.allclose(np.array(b0["rms"], float), np.array(d1["development"]["B0_meV"], float), equal_nan=True)
    identity = np.zeros_like(s)
    identity[(r == 0).all(axis=1)] = np.eye(nw)
    assert np.allclose(s, identity, atol=1e-8)
    dest = Path("fits")/material/str(args.shell)/args.arm
    dest.mkdir(parents=True, exist_ok=True)
    if args.seed >= 0:
        start = time.monotonic()
        if args.arm == "C2":
            sigma = (.01, .05, .20)[args.seed]
            with np.load(folder/"model.npz") as saved:
                guides = saved["centers"]
            assert len(np.unique(guides)) == nw
            mesh = np.asarray(model.mesh)
            grid = np.array(list(product(*(np.arange(v)/v for v in mesh))))
            hg, sg = matrices(ao, grid)
            hk = []
            for hk_ao, sk_ao in zip(hg, sg):
                frame, _ = iwf(hk_ao, sk_ao, guides, sigma)
                hk.append(frame.conj().T @ hk_ao @ frame)
            images = 2**np.sum((2*abs(r)==mesh) & (mesh%2==0), axis=1)
            h = fourier(np.exp(-2j*np.pi*r@grid.T)/len(grid), np.array(hk))/images[:,None,None]
            s = identity
            fit_info = dict(sigma=sigma, steps=0, status="constructed", parameters=0)
        else:
            h, s, res = fit_direct(r,h,dev,check_kpoints(),target,ao.ef,args.arm=="C1n",args.seed)
            if not res.success and res.nit < 15000:
                raise RuntimeError(res.message)
            fit_info = dict(steps=res.nit, status=str(res.message), parameters=len(res.x))
        metrics = score(r,h,s,dev,target,ao.ef)
        np.savez(dest/f"{args.seed}.npz", h=h,s=s,r=r)
        metrics.update(seed=args.seed, seconds=time.monotonic()-start, **fit_info)
        (dest/f"{args.seed}.json").write_text(json.dumps(metrics))
        return
    choices = [json.loads((dest/f"{seed}.json").read_text()) for seed in range(3)]
    best = min(choices,key=lambda x:x["rms"][0])
    val = val_kpoints()
    ref = references(ao,val,offset,n)
    b0_val = score(r,h,s,val,ref,ao.ef)
    assert np.allclose(np.array(b0_val["rms"], float), np.array(d1["validation"]["B0_meV"], float), equal_nan=True)
    with np.load(dest/f"{best['seed']}.npz") as saved:
        best["validation"] = score(r,saved["h"],saved["s"],val,ref,ao.ef)
    with np.load(folder/"model.npz") as saved:
        d1_params = saved["x"].size
    (dest/"comparison.json").write_text(json.dumps(dict(material=material,shell=args.shell,
        arm=args.arm, selected=best, development_all=[c["rms"][0] for c in choices],
        D1=dict(rms=d1["validation"]["rms_meV"],ghost=d1["validation"]["ghost_strict_k"],
                parameters=d1_params,seconds=d1["seconds"]), B0=dict(**b0_val,
                refitted_parameters=0), radius_A=d1["radius_A"], translations=len(r)),indent=2))


if __name__ == "__main__":
    main()
