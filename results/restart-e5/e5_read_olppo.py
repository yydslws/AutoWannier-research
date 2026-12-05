"""Read scalar OpenMX v3 OLP/OLPpo blocks, preserving native orbital order."""
from pathlib import Path
import json
import h5py
import numpy as np

def blocks(path):
    with open(path,"rb") as f:
        def read(dtype,count):
            x=np.fromfile(f,dtype,count)
            assert len(x)==count
            return x
        i=lambda n:read("<i4",n)
        d=lambda n:read("<f8",n)
        atoms,flag,_,_,_,copies=i(6)
        assert flag==12
        order,=i(1)
        d(4*(copies+1))
        images=i(4*(copies+1)).reshape(-1,4)[:,1:]
        counts=i(atoms)
        nneigh=i(atoms)+1
        neighbors=[i(n)-1 for n in nneigh]
        shifts=[i(n) for n in nneigh]
        d(24)
        pos=d(4*atoms).reshape(-1,4)[:,1:]
        keys=[(tuple(images[t]),a,b) for a in range(atoms) for b,t in zip(neighbors[a],shifts[a])]
        sizes=[counts[a]*counts[b] for _,a,b in keys]
        length=sum(sizes)
        d(length)
        arr=np.vstack([d(length) for _ in range(1+3*order)])
        out={}
        start=0
        for key,size in zip(keys,sizes):
            _,a,b=key
            out[key]=arr[:,start:start+size].reshape(len(arr),counts[a],counts[b])
            start+=size
        return pos,out
if __name__=="__main__":
    from os import environ
    root=Path(environ["AW_DATA"])
    for m in "BP GaN InSe WS2 graphene hBN".split():
        src=root/"l7-dual-36mat-20261201/runs"/m
        pre=Path(json.loads((src/"run.json").read_text())["inputs"])
        pos,out=blocks(pre.parent/"raw/openmx.scfout")
        with h5py.File(pre/"overlaps.h5") as f:
            err=[]
            for key in f:
                *r,a,b=json.loads(key)
                err.append(np.max(abs(f[key][:]-out[tuple(r),a-1,b-1][0])))
        print(m,len(out),max(err),flush=True)
