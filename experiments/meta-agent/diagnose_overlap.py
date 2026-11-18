"""Read completed gauges; diagnose midpoint normalization without changing a solver."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import h5py
from metrics import AO
from evaluation import read_complex
from prepare import dump

p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('model',type=Path)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
ao=AO(a.inputs);ks=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
with h5py.File(a.model/'W_AO.h5') as f:w=read_complex(f['W_AO']).transpose(0,2,1)
pos=np.repeat(np.loadtxt(a.inputs/'site_positions.dat'),ao.counts,axis=1)
delta=np.array([1/12,0.,0.]);b=ao.B[:2,:2]@delta[:2]
phase=np.exp(-.5j*(b@pos[:2]));largest_sv=0.;largest_diagonal=0.;normalization_error=0.
for i,k in enumerate(ks):
    j=((i//12+1)%12)*12+i%12
    s=np.einsum('r,rij->ij',np.exp(2j*np.pi*(ao.r@k)),ao.s)
    normalization_error=max(normalization_error,float(np.max(abs(w[i].conj().T@s@w[i]-np.eye(w.shape[2])))))
    mid=k+delta/2
    smid=np.einsum('r,rij->ij',np.exp(2j*np.pi*(ao.r@mid)),ao.s)
    cross=w[i].conj().T@(phase[:,None]*smid*phase[None,:])@w[j]
    largest_sv=max(largest_sv,float(np.linalg.svd(cross,compute_uv=False)[0]))
    largest_diagonal=max(largest_diagonal,float(np.max(abs(np.diag(cross)))))
dump(a.output,dict(direction_fractional=delta.tolist(),max_midpoint_singular_value=largest_sv,
    max_midpoint_diagonal=largest_diagonal,max_gauge_metric_normalization_error=normalization_error,
    note='Only +x neighbor direction; a midpoint singular value >1 violates exact-overlap contraction. No solver change.'))
print(a.output)
