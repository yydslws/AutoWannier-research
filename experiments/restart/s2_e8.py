"""E8 development comparisons and supercell scaling. All decisions use development points."""
import argparse
import json
import os
import resource
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import spglib
from e5b_core import FixedHFitter, MaskedHermitianBasis, extract_b0_and_masks, native_ao_conn_blocks
from r2_core import AO, Model, dev_kpoints, rms
from s2_e5b_final import (build_dev_projector_ref, eval_ao_truth_full, eval_model_wys,
                          get_win_ev, pick_dev_selected)
from s2_e8_fit import fit_geometry, fit_h
from s2_probe import error_stats, get_tau_ao

DEVELOPMENT = ("hBN", "WS2", "GaN", "HfS2", "PtS2", "ZrSe2")
LARGE = ("MoS74", "TBG76")
LAMBDAS = (0.001, 0.01, 0.1)


def symmetry(ao):
    if ao.spinful:
        raise ValueError("E8 assumes spinless time reversal")
    site = np.loadtxt(ao.pre / "site_positions.dat")
    elements = np.loadtxt(ao.pre / "element.dat", dtype=int)
    sym = spglib.get_symmetry_dataset((ao.lat.T, np.linalg.solve(ao.lat, site).T, elements),
                                      symprec=1e-3)
    normal = np.cross(ao.lat[:, 0], ao.lat[:, 1])
    normal /= np.linalg.norm(normal)
    c2 = 2*np.outer(normal, normal) - np.eye(3)
    zero = any(np.array_equal(r, -np.eye(3)) or np.allclose(ao.lat@r@np.linalg.inv(ao.lat), c2)
               for r in sym.rotations)
    return sym.international, zero


def pipeline(fn, k, size, pool):
    pieces = list(pool.map(fn, (np.arange(i, min(i+size, len(k))) for i in range(0, len(k), size))))
    return {key: (sum((p[key] for p in pieces), []) if key == "specs" else
                  sum(p[key] for p in pieces) if np.isscalar(pieces[0][key]) else
                  np.concatenate([p[key] for p in pieces])) for key in pieces[0]}


def score(r, h, a, k, truth, ao, occ, bands, zero, pool):
    n = truth["e_target"].shape[1]
    def evaluate(ids):
        return eval_model_wys(r, ao.lat, h, a, k[ids], n, occ, bands, [truth["specs"][i] for i in ids])
    pred = pipeline(evaluate, k, 1 if h.shape[-1] > 100 else 32, pool)
    all_b, ef2 = rms(pred["e"][:, :n]-truth["e_target"], truth["e_target"], ao.ef)
    def stats(key, mask):
        return error_stats(pred[key][mask], truth[key][mask]) if mask.any() else {}
    v = stats("vcv_sq", truth["v2_mask"])
    b = stats("omega_band", truth["band_mask"])
    valid = truth["omega_valid"]
    o = stats("omega_occ", valid)
    occ_rms = float(np.sqrt(np.mean(pred["omega_occ"][valid]**2))) if valid.any() else None
    opt = error_stats(pred["opt_flat"], truth["opt_ref_flat"])["rel_rms_pct"]
    ingredients = ([opt, v.get("rel_rms_pct"), 100*occ_rms] if zero else
                   [v.get("rel_rms_pct"), b.get("rel_rms_pct"), o.get("rel_rms_pct")])
    geom = np.mean([x for x in ingredients if x is not None and np.isfinite(x)])
    lookup = {tuple(np.round(p % 1, 9) % 1): i for i,p in enumerate(k)}
    pairs = [(i, lookup[key]) for i,p in enumerate(k) if (key := tuple(np.round(-p % 1, 9) % 1)) in lookup]
    tr = np.array([pred["omega_occ"][i]+pred["omega_occ"][j] for i,j in pairs if valid[i] and valid[j]])
    return dict(dev_band_all_meV=all_b, band_Ef2_meV=ef2, vcv_sq=v, omega_band=b, omega_occ=o,
                omega_occ_rms=occ_rms, omega_excluded=int((~valid).sum()), omega_used=int(valid.sum()),
                trs_pair_rms=float(np.sqrt(np.mean(tr**2))) if tr.size else None, dev_geom_score=float(geom))


def shell_reference(root, mat, shell, k, truth, ef):
    p = root/"restart-e4/fits"/mat/str(shell)/"C1o"
    if (p/"comparison.json").exists():
        sel = json.loads((p/"comparison.json").read_text())["selected"]
        with np.load(p/f"{sel['seed']}.npz") as d:
            return d["r"], sel["rms"][0]
    with np.load(root/"restart-s2/e6a_models"/mat/str(shell)/"C1o+r.npz") as d:
        r, h = d["r"], d["h"]
    hk = (np.exp(2j*np.pi*k@r.T) @ h.reshape(len(r), -1)).reshape(len(k), *h.shape[1:])
    target = truth["e_target"]
    return r, rms(np.linalg.eigvalsh(hk)[:, :target.shape[1]]-target, target, ef)[0]


def run(mat, shell, workers, out):
    t0 = monotonic()
    root = Path(os.environ["AW_DATA"])
    src = (root/"large-system-compare-20261202"/mat/"ours" if mat in LARGE else
           root/"l7-dual-36mat-20261201/runs"/mat)
    base = src/"all_target"
    cfg = json.loads((base/"scdm_config.json").read_text())
    n, off, nw = (cfg[key] for key in ("common_target_count", "common_target_offset", "num_wann"))
    ao = AO(json.loads((src/"run.json").read_text())["inputs"])
    spacegroup, zero = symmetry(ao)
    b0 = Model(base, mesh=cfg["kmesh"])
    conn = native_ao_conn_blocks(ao)
    tc = get_tau_ao(ao)
    timer_only = mat == "ZnPS3"
    scaling = mat not in DEVELOPMENT
    if scaling:
        nx, ny = np.maximum(4, np.ceil(np.linalg.norm(ao.B[:, :2], axis=0)/0.10).astype(int))
        k = np.array([(i/nx,j/ny,0.) for i in range(nx) for j in range(ny)])
    else:
        k = dev_kpoints()
    final = None
    if not timer_only:
        if scaling:
            final = np.random.default_rng(20261207).random((128, 3))
            final[:, 2] = 0
        else:
            final = np.load(root/"restart-s2/final_kpts.npy")
        if set(map(tuple, final % 1)) & set(map(tuple, k % 1)):
            raise ValueError("Evaluation grid overlaps development")
    label = f"{mat}-{shell}"
    out.mkdir(parents=True, exist_ok=True)
    def emit(row):
        with (out/f"{label}.jsonl").open("a") as f:
            print(json.dumps(dict(material=mat, shell=shell, job=os.environ.get("PBS_JOBID"),
                                  peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                                  **row), default=lambda x: x.item()), file=f)
        print(label, row.get("phase"), row.get("arm"), row.get("lam"), round(monotonic()-t0,1), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        size = 1 if nw > 100 else 16
        ed = np.concatenate(list(pool.map(ao.bands, [k[i:i+size] for i in range(0,len(k),size)])))
        occ = int(np.median(np.sum(ed<ao.ef, axis=1)))-off
        if not 0 < occ < n:
            raise ValueError(f"Window excludes a band edge: {occ=} {n=}")
        win = get_win_ev(ed[:, off:off+n], ao.ef)
        bands = np.flatnonzero((abs(ed[:, off:off+n]-ao.ef)<=win).any(axis=0)).tolist() or list(range(n))
        def truth_at(points):
            def eval_chunk(ids):
                return eval_ao_truth_full(ao, conn, tc, points[ids], off, n, occ, bands, win,
                                          batch_size=size)
            t = pipeline(eval_chunk, points, size, pool)
            gaps = t["e_target"][:, occ]-t["e_target"][:, occ-1]
            t["omega_valid"] = gaps >= (0.05 if mat=="TBG76" else 1e-4)
            return t
        truth = truth_at(k)
        valid = truth["omega_valid"]
        ao_rms = np.sqrt(np.mean(truth["omega_occ"][valid]**2))
        emit(dict(phase="development_truth", seconds=monotonic()-t0, nw=nw, nk=len(k), nocc=occ,
                  spacegroup=spacegroup, omega_zero=zero, omega_ao_rms=ao_rms if not timer_only else None,
                  omega_excluded=int((~valid).sum())))
        pref = build_dev_projector_ref(b0,k,n,nw,ao.ef,win)
        start = monotonic()
        if not scaling:
            sr, cap = shell_reference(root,mat,shell,k,truth,ao.ef)
        # B0 uses the same unaliased, double-density mesh as E7.
        max_radius = 9 if scaling else 11
        info = extract_b0_and_masks(ao,base,conn,b0.r,pool=pool,radius=max_radius)
        lookup = {tuple(v):i for i,v in enumerate(b0.r)}
        rr = info["r"]
        lookup_a = {tuple(v):i for i,v in enumerate(rr)}
        if not scaling and any(tuple(v) not in lookup_a for v in sr):
            shell_a = extract_b0_and_masks(ao,base,conn,sr,pool=pool)["A_b0r"]
        elif not scaling:
            shell_a = info["A_b0r"][:, [lookup_a[tuple(v)] for v in sr]]
        emit(dict(phase="B0", seconds=monotonic()-start))
        final_truth = None
        schemes = ([(7,9)] if scaling else [None, (5,7), (7,9), (9,11)])
        for radii in schemes:
            if radii:
                tau = info["tau_unwrap"]
                delta = tau[None,:,:]-tau[:,None,:]
                dist = np.array([np.linalg.norm(delta+v@ao.lat.T,axis=-1) for v in rr])
                mh, ma = (dist <= v+1e-9 for v in radii)
                keep = ma.any(axis=(1,2))
                r = rr[keep]
                mh, ma = mh[keep], ma[keep]
                a = info["A_b0r"][:, keep]*ma
            else:
                r, mh, ma, a = sr, None, None, shell_a
            hb, ab = MaskedHermitianBasis(r,nw,mh), MaskedHermitianBasis(r,nw,ma)
            h = b0.h[[lookup[tuple(v)] for v in r]] * hb.mask
            args = (r,k,truth,pref)
            if scaling:
                arms = ["large-J1R"] + (["large-J2"] if mat=="MoS74" else [])
            elif radii:
                arms = [f"V3-{radii[0]}-{radii[1]}"]
            else:
                arms = ["V0","V1","V2","V4"]
            def evaluate(model, points, t):
                return score(r,*model,points,t,ao,occ,bands,zero,pool)
            if scaling and not timer_only:
                ds = evaluate((h,a),k,truth)
                cap = ds["dev_band_all_meV"]
            models = {"B0":(h,a)} if scaling else {}
            j1cache = {}
            for arm in arms:
                fast = scaling or arm=="V4"
                group_workers = workers if fast else 1
                candidates = []
                for lam in ((0.01,) if timer_only else LAMBDAS):
                    key = (fast,lam)
                    if key not in j1cache:
                        start = monotonic()
                        hh, res = fit_h(r,h,k,truth,pref,hb,lam,pool,group_workers,fast)
                        j1cache[key] = hh, monotonic()-start, res.nit, str(res.message)
                    hh, jseconds, jsteps, jstatus = j1cache[key]
                    start = monotonic()
                    hf, af, res = fit_geometry(r,ao.lat,hh,a,k,truth,pref,occ,hb,ab,zero,lam,pool,
                                               group_workers,fast,arm in ("V0","large-J2"),arm=="V2")
                    seconds = monotonic()-start
                    ds = {} if timer_only else evaluate((hf,af),k,truth)
                    emit(dict(phase="fit",arm=arm,lam=lam,j1_seconds=jseconds,second_seconds=seconds,
                              j1_steps=jsteps,j1_status=jstatus,steps=res.nit,status=str(res.message),
                              nH=hb.n_params,nA=2*ab.n_params, dev=ds))
                    candidates.append(dict(dev_stats=ds, model=(hf,af), lam=lam))
                if not timer_only:
                    selected = pick_dev_selected(candidates,cap)
                    models[arm] = selected["model"]
                    emit(dict(phase="selection",arm=arm,lam=selected["lam"]))
            if models and not timer_only:
                if final_truth is None:
                    start = monotonic()
                    final_truth = truth_at(final)
                    emit(dict(phase="evaluation_truth",seconds=monotonic()-start))
                for arm,model in models.items():
                    emit(dict(phase="evaluation",arm=arm,metrics=evaluate(model,final,final_truth)))
        emit(dict(phase="complete",seconds=monotonic()-t0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("material", choices=(*DEVELOPMENT,*LARGE,"ZnPS3"))
    parser.add_argument("shell",type=int,choices=(0,1,2))
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--out",type=Path,default=Path("e8_results"))
    opts = parser.parse_args()
    run(opts.material, opts.shell, opts.workers, opts.out)
