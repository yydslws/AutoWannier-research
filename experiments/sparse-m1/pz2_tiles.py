"""Build periodic TBG3676 tiles and assemble complete core-owned rows."""
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from chunk_mem_probe import build_chunk, run_case, write_poscar
from structure import bilayer

root = Path.cwd()
prior = root.parents[1] / "pz-1206/stitch"
basis = prior / "basis"
cell = np.diag([1., 1., 24.])
cell[:2,:2], coords = bilayer(18, 17)
frac = np.asarray(coords)


def tile(div, num, halo):
    i, j = divmod(num, div)
    return build_chunk(cell, frac, (i/div,(i+1)/div), (j/div,(j+1)/div), halo)


def plan():
    old = json.loads((prior/"probe-result.json").read_text())
    cases = [c for c in old["cases"] if c.get("float_type") == "fp32"]
    cases += json.loads((prior/"matrix-result.json").read_text())["tiles"]
    fit = np.polyfit([c["n_atoms"] for c in cases],
                     [c["infer"]["max_rss_kb"]/2**20 for c in cases], 1)
    tasks = []
    for halo, start in [(18,6),(22,10)]:
        for div in range(start,51):
            largest = 0
            for num in range(div**2):
                atoms = len(tile(div,num,halo)[2])
                largest = max(largest,atoms)
                if np.polyval(fit,largest)>68:
                    break
            else:
                tasks.extend([[halo,div,num] for num in range(div**2)])
                print(halo,div,largest,np.polyval(fit,largest),flush=True)
                break
        else:
            raise ValueError("No feasible partition")
    (root/"plan.json").write_text(json.dumps(tasks))


def worker(rank, workers):
    for halo,div,num in tasks[rank::workers]:
        name = f"h{halo}t{num}"
        out = root/(name+".npz")
        if out.exists():
            continue
        box, xyz, meta, core, _ = tile(div,num,halo)
        pos = root/(name+".POSCAR")
        write_poscar(pos,name,box,xyz)
        record,pred = run_case(name,root,basis,pos)
        assert record["infer"]["max_rss_kb"] <= 70*2**20
        with h5py.File(pred) as f:
            pairs=f["atom_pairs"][:]
            mask=core[pairs[:,3]]
            assert not np.any(pairs[mask,:3])
            a,b=np.asarray(meta)[pairs[mask,3]],np.asarray(meta)[pairs[mask,4]]
            keys=np.column_stack((b[:,1:]-a[:,1:],np.zeros(len(a),int),a[:,0],b[:,0]))
            assert np.all(f["chunk_shapes"][:]==13)
            data=f["entries"][:].reshape(-1,169)[mask]
        with out.with_suffix(".tmp").open("wb") as fp:
            np.savez(fp,keys=keys,data=data)
        (root/(name+".json")).write_text(json.dumps(record))
        out.with_suffix(".tmp").replace(out)


def assemble():
    full=root/"geometry"
    full.mkdir(exist_ok=True)
    pos=root/"POSCAR"
    write_poscar(pos,"TBG3676",cell,frac)
    if not (full/"overlap.h5").exists():
        subprocess.run(["dock","compute","overlap",str(pos),str(basis),"openmx","-o",str(full)],check=True)
    with h5py.File(full/"overlap.h5") as ref:
        pairs=ref["atom_pairs"][:]
        lookup={tuple(p):i for i,p in enumerate(pairs)}
        reverse=np.array([lookup[(-x,-y,-z,j,i)] for x,y,z,i,j in pairs])
        for halo in (18,22):
            out=root/f"halo{halo}"
            out.mkdir(exist_ok=True)
            for file in ["POSCAR","info.json","overlap.h5"]:
                if not (out/file).exists():
                    (out/file).symlink_to(full/file)
            seen=np.zeros(len(pairs),int)
            rows=np.empty((len(pairs),13,13))
            for h,div,num in tasks:
                if h!=halo:
                    continue
                with np.load(root/f"h{h}t{num}.npz") as part:
                    ids=[lookup[tuple(p)] for p in part["keys"]]
                    np.add.at(seen,ids,1)
                    rows[ids]=part["data"].reshape(-1,13,13)
            assert np.all(seen==1)
            with h5py.File(out/"pending.h5","w") as f:
                for key in ["atom_pairs","chunk_shapes","chunk_boundaries"]:
                    ref.copy(key,f)
                f["entries"]=((rows+rows[reverse].transpose(0,2,1))/2).ravel()
            (out/"pending.h5").replace(out/"hamiltonian_pred.h5")
    with h5py.File(root/"halo18/hamiltonian_pred.h5") as a,h5py.File(root/"halo22/hamiltonian_pred.h5") as b:
        delta=(a["entries"][:]-b["entries"][:])*1000
    onsite=np.diagonal(delta.reshape(-1,13,13)[(pairs[:,3]==pairs[:,4]) & ~pairs[:,:3].any(axis=1)],axis1=1,axis2=2)
    sites=pairs[(pairs[:,3]==pairs[:,4]) & ~pairs[:,:3].any(axis=1),3]
    results={"rms_meV":float(np.mean(delta**2)**.5),"max_meV":float(np.max(abs(delta)))}
    for halo in (18,22):
        div=next(d for h,d,_ in tasks if h==halo)
        u=(frac[sites,:2]*div)%1
        distance=(np.minimum(u,1-u)/div/np.linalg.norm(np.linalg.inv(cell)[:,:2],axis=0)).min(axis=1)
        bins={}
        for lo in range(0,int(distance.max())+1,2):
            values=onsite[(distance>=lo)&(distance<lo+2)]
            if values.size:
                bins[str(lo)]={"count":values.size,"mean_meV":float(values.mean()),"rms_meV":float(np.mean(values**2)**.5)}
        results[str(halo)]=bins
    manifests=[json.loads((root/f"h{h}t{n}.json").read_text()) for h,_,n in tasks]
    results["tiles"] = [{"name":r["name"],"peak_GiB":max(r["overlap"]["max_rss_kb"],r["infer"]["max_rss_kb"])/2**20}
                        for r in manifests]
    (root/"matrix.json").write_text(json.dumps(results,indent=2))


if sys.argv[1]=="plan":
    plan()
else:
    tasks=json.loads((root/"plan.json").read_text())
    if sys.argv[1]=="worker":
        worker(*map(int,sys.argv[2:]))
    else:
        assemble()
