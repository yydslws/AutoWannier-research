"""Separate on-mesh subspace error from off-mesh interpolation on existing models."""
import argparse
import itertools
import json
import os
from pathlib import Path
import h5py
import numpy as np
import scipy.linalg as la
from catalog import shells
from metrics import AO,Model,compare
from evaluation import read_complex
from prepare import ROOT,dump,digest

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
if args.output.exists():raise SystemExit('Refusing overwrite')
base=Path(os.environ['AW_DATA'])/'meta-agent';inputs=base/'inputs/ZrS2';ao=AO(inputs);groups=shells(inputs)
ks=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
dev=np.array(json.loads((ROOT/'experiments/window-search/configs/ZrS2-auto.json').read_text())['window_search_train_kpoints'])
refdev=ao.bands(dev)[:,4:18];states=[]
for k in ks:
 ph=np.exp(2j*np.pi*(ao.r@k));h=np.einsum('r,rij->ij',ph,ao.h);s=np.einsum('r,rij->ij',ph,ao.s)
 h=(h+h.conj().T)/2;s=(s+s.conj().T)/2
 e,c=la.eigh(h,s);sv,su=la.eigh(s);half=(su*np.sqrt(sv))@su.conj().T
 states.append((e,c,s,half))
reference=np.array([x[0][4:18] for x in states]);rows=[]
for reportfile in sorted((base/'pilot/ZrS2').rglob('disentangle-report.json')):
 directory=reportfile.parent
 with h5py.File(directory/'W_AO.h5') as f:w=read_complex(f['W_AO']).transpose(0,2,1)
 pop=[];orb=[];ideal=[];norm=[];projected=[]
 for i,(e,c,s,half) in enumerate(states):
  pop.append(np.sum(abs(c.conj().T@s@w[i])**2,axis=1))
  orb.append(np.sum(abs(half@w[i])**2,axis=1)/14)
  ideal.append(np.sum(abs(half@c[:,4:18])**2,axis=1)/14)
  norm.append(float(np.max(abs(w[i].conj().T@s@w[i]-np.eye(14)))))
 pop=np.array(pop);orb=np.mean(orb,axis=0);ideal=np.mean(ideal,axis=0)
 shell=[dict(shell=g['id'],model_lowdin_weight=float(orb[np.array(g['indices'])-1].sum()),
   ideal_target_lowdin_weight=float(ideal[np.array(g['indices'])-1].sum())) for g in groups]
 model=Model(directory,mesh=12);train=compare(reference,model.bands(ks),ao.ef)
 outside=pop.copy();outside[:,4:18]=0
 outside_mean=np.mean(outside,axis=0)
 rows.append(dict(model=str(directory),model_sha256=digest(directory/'H_k_wann.h5'),training=train,
  development=compare(refdev,model.bands(dev),ao.ef),max_metric_normalization_error=max(norm),
  mean_target_subspace_coverage=float(np.mean(pop[:,4:18].sum(axis=1)/14)),
  worst_target_subspace_coverage=float(np.min(pop[:,4:18].sum(axis=1)/14)),
  per_target_band_mean_coverage=np.mean(pop[:,4:18],axis=0).tolist(),
  largest_outside_band_components=[dict(AO_band_zero_based=int(i),mean_projector_weight=float(outside_mean[i]),
    min_energy_eV=float(min(s[0][i] for s in states)),max_energy_eV=float(max(s[0][i] for s in states)))
      for i in np.argsort(outside_mean)[::-1][:8]],shell_weights=shell))
dump(args.output,dict(rows=rows,split='training_and_development_only',blind_opened=False,
 note='These are new pilot models, not the historical 635 meV model. MLWF unitaries preserve the on-mesh eigenvalues/projector.'))
print(json.dumps([dict(model=r['model'],training_RMS_meV=r['training']['all_target']['RMS_meV'],
 development_RMS_meV=r['development']['all_target']['RMS_meV'],target_coverage=r['mean_target_subspace_coverage']) for r in rows],indent=2))
