"""Prospective five-tier comparison on archived development points."""
import argparse
import itertools
import json
import os
from pathlib import Path

import h5py
import numpy as np
from tools.evaluation import AO, Model, read_complex
from workflow.run import Server
from workflow.selection import EXTRAS_FINAL, EXTRAS_SOC, candidates, dump, load, metrics
from window_capacity import select_tier, window_margin


def validate(name, min_margin, spinor, phase, tier_number):
    src = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs" / name
    out = Path(os.environ["PBS_JOBID"]) / name
    out.mkdir(parents=True)
    run = load(src / "run.json")
    ao = AO(run["inputs"])
    mesh = run["fine_mesh"]
    energies = ao.bands(list(itertools.product(*(np.arange(n)/n for n in mesh))))
    tiers = load(src / "candidates.json")
    base = tiers[0]["config"]
    n, offset = run["target_count"], run["target_offset"]
    if len(tiers) == 1:
        generated = candidates(base, base, energies, run["L"], run["U"], run["fermi_level"],
                               n, offset, kmesh=mesh, extras=EXTRAS_SOC if spinor else EXTRAS_FINAL,
                               spinful=spinor, soc_scdm_mode=base.get("soc_scdm_mode","paired_qr"),
                               soc_degeneracy_tol_eV=base.get("soc_degeneracy_tol_eV",0.005),
                               clip_to_manifold=base.get("scdm_frozen_clip_to_manifold", False))
        tiers = [t for t in generated if t["id"].endswith("-mu0")]
    assert len(tiers) == 5
    models = load(Path(__file__).with_name("frozen-tier-ridge.json"))
    server = Server(run["inputs"], src/"solver-config.json", os.environ["AW_JULIA"], out/"solver.log")
    rows = []
    end = offset + n
    gap = float(np.min(energies[:, end] - energies[:, end-1]))
    try:
        for i, tier in enumerate(tiers if phase != "checkpoints" else [], 1):
            if tier["error"]:
                raise ValueError(tier["error"])
            cfg = dict(tier["config"], use_MLWF=False, mlwf_initial_global_seed=run["search_seed"],
                       subspace_opt_keep_pre_joint=False, subspace_opt_post_mlwf=False)
            folder = out / f"init-{i}"
            answer = server.invoke(dict(cfg, subspace_opt_mode="none"), folder)
            if not answer["success"]:
                raise RuntimeError(answer["error"])
            sc = answer["report"]["scdm"]
            sigma = float(np.sqrt(max(0, np.min(sc["gram_eigenvalues"]))))
            with h5py.File(folder/"U_optimized.h5") as f:
                u = read_complex(f["U_optimized"])
            first = offset - cfg["scdm_exclude_bands"]
            residual = max(0., 1.-np.sum(abs(u[:,:,first:first+n])**2)/(len(u)*n))
            available = (energies[:,cfg["scdm_exclude_bands"]:] <=
                         energies[:,end-1,None]+cfg["subspace_opt_outer_pad_eV"]).sum(axis=1)
            feat = [gap, window_margin(available,cfg["num_wann"],spinor=spinor,input_spinful=ao.spinful),sigma,residual]
            score = float(np.mean([np.dot(m["coef"],feat)+m["intercept"] for m in models]))
            rows.append(dict(tier=i,features=feat,score=score))
        if rows:
            eligible = sorted((r for r in rows if r["features"][1] >= min_margin), key=lambda r: r["score"])
            dump(out/"selection.json",dict(rows=rows,selected=select_tier(rows,min_margin),
                 top_two=[r["tier"] for r in eligible[:2]], min_margin=min_margin,spinor=spinor))
        if phase == "predict":
            return
        ref = np.load(src/"development-reference.npz")
        for i,tier in enumerate(tiers,1):
            if tier_number and i != tier_number:
                continue
            cfg = dict(tier["config"], mlwf_initial_global_seed=run["search_seed"],use_MLWF=False,
                       subspace_opt_iters=400,subspace_opt_post_mlwf=False,subspace_opt_keep_pre_joint=False)
            if phase == "checkpoints":
                cfg.update(subspace_opt_checkpoints=True, subspace_opt_checkpoint_iters=[50,100,200,400])
            folder = out / f"short-{i}"
            answer = server.invoke(cfg,folder)
            if not answer["success"]:
                raise RuntimeError(answer["error"])
            if phase == "checkpoints":
                steps = answer["report"]["subspace_opt_iterations"]
                records = {}
                for step in cfg["subspace_opt_checkpoint_iters"]:
                    checkpoint = folder/"checkpoints"/str(step)
                    if steps < step:
                        checkpoint = folder/"checkpoints/joint"
                    pred = Model(checkpoint,mesh=mesh).bands(ref["k"])[:,:n]
                    records[step] = dict(actual_steps=min(steps,step),
                        development=metrics(ref["reference"],pred,cfg["fermi_level"]),
                        seconds=load(checkpoint/"stats.json")["seconds"])
                dump(folder/"development.json",records)
                continue
            pred = Model(folder,mesh=mesh).bands(ref["k"])[:,:n]
            dump(folder/"development.json",metrics(ref["reference"],pred,cfg["fermi_level"]))
    finally:
        server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--min-margin", type=int, default=1)
    parser.add_argument("--spinor", action="store_true")
    parser.add_argument("--phase", choices=["both","predict","checkpoints"], default="both")
    parser.add_argument("--tier", type=int, choices=range(1,6))
    args = parser.parse_args()
    validate(args.name,args.min_margin,args.spinor,args.phase,args.tier)
