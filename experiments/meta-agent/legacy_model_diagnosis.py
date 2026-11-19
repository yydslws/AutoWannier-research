"""Read original 635-meV model; no new blind data or solver execution."""
import argparse
import itertools
import json
import os
from pathlib import Path
import h5py
import numpy as np
import scipy.linalg as la
from metrics import AO,Model,compare
from catalog import shells
from overlap_scan import directions,matrix,MODES
from evaluation import read_complex
from prepare import dump,digest
from window_error_floor import forced_interval_error


def main():
 p=argparse.ArgumentParser();p.add_argument('--incoming',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise SystemExit('Refusing overwrite')
 base=Path(os.environ['AW_DATA'])/'meta-agent';inputs=base/'inputs/ZrS2';ao=AO(inputs);groups=shells(inputs)
 legacy=base/'overlap-investigation/github-reference/ablation-b3b1ef9';plan=json.loads((legacy/'plan.json').read_text())
 path=a.incoming/'source/share/lws/projects/autowannier/control/ablation-20261111/outputs/T2-ZrS2-search-202611113/36035/t0082'
 expected='da55b010920d6c7ea77d1d3fc12e7ec9a87932a0df559ae24cc69f07fed2523c'
 if digest(path/'H_k_wann.h5')!=expected:raise ValueError('Historical H hash mismatch')
 report=json.loads((path/'report.json').read_text());windows=report['windows'];model=Model(path,mesh=12)
 with h5py.File(path/'W_AO.h5') as f:W=read_complex(f['W_AO']).transpose(0,2,1)
 with h5py.File(path/'H_k_wann.h5') as f:H=read_complex(f['H_k_wann']).transpose(0,2,1)
 ks=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
 states=[];pop=[];bnd=[];normalization=[];ritz=[];herror=[];target_shell=[];selected_shell=[]
 for i,k in enumerate(ks):
  phase=np.exp(2j*np.pi*(ao.r@k));h=np.einsum('r,rij->ij',phase,ao.h);s=np.einsum('r,rij->ij',phase,ao.s)
  h=(h+h.conj().T)/2;s=(s+s.conj().T)/2;e,c=la.eigh(h,s);sv,su=la.eigh(s);half=(su*np.sqrt(sv))@su.conj().T
  states.append((e,c,s,half));pop.append(np.sum(abs(c.conj().T@s@W[i])**2,axis=1))
  normalization.append(float(np.max(abs(W[i].conj().T@s@W[i]-np.eye(14)))))
  projected=W[i].conj().T@h@W[i];ritz.append(la.eigvalsh((projected+projected.conj().T)/2))
  herror.append(float(np.max(abs(projected-H[i]))))
  active=np.flatnonzero((e>windows['outer'][0])&(e<=windows['outer'][1]+1e-10))+1
  frozen=np.flatnonzero((e>windows['outer'][0])&(e<=windows['frozen_upper_eV']))+1
  removed=windows['capacity_removed_1based'][i];frozen=[x for x in frozen if x not in removed]
  bound,_,_=forced_interval_error(e,active,frozen,4,14);bnd.append(bound)
  target_shell.append(np.sum(abs(half@c[:,4:18])**2,axis=1)/14)
  selected_shell.append(np.sum(abs(half@W[i])**2,axis=1)/14)
 reference=np.array([s[0][4:18] for s in states]);ritz=np.array(ritz);pop=np.array(pop)
 splits={}
 for name,points in [('training_mesh',ks),('legacy_development',np.array(plan['kpoints']['train'])),('legacy_test',np.array(plan['kpoints']['test']))]:
  r=ao.bands(points)[:,4:18];splits[name]=compare(r,model.bands(points),ao.ef)
 norm=max(normalization)
 if norm>1e-5:raise ValueError('Historical W is not AO-metric orthonormal; no overlap comparison allowed')
 sigma={m:[] for m in MODES};worst={}
 pos=np.repeat(np.loadtxt(inputs/'site_positions.dat'),ao.counts,axis=1)
 for d in directions(ao):
  delta=np.r_[np.array(d)/12,0.];b=ao.B[:2,:2]@delta[:2];dot=b@pos[:2]
  phase=[np.exp(-2j*np.pi*dot),np.exp(-1j*dot),np.exp(-.5j*dot)]
  for i,k in enumerate(ks):
   j=((i//12+d[0])%12)*12+(i%12+d[1])%12
   si=states[i][2];sj=states[j][2];sm=np.einsum('r,rij->ij',np.exp(2j*np.pi*(ao.r@(k+delta/2))),ao.s)
   for mode in MODES:
    overlap=W[i].conj().T@matrix(mode,si,sj,sm,phase)@W[j];value=float(la.svdvals(overlap)[0]);sigma[mode].append(value)
    if mode not in worst or value>worst[mode]['value']:worst[mode]=dict(value=value,k=k.tolist(),delta=delta.tolist())
 outside=pop.copy();outside[:,4:18]=0;outside_mean=outside.mean(axis=0)
 selected_shell=np.mean(selected_shell,axis=0);target_shell=np.mean(target_shell,axis=0)
 result=dict(historical_model=str(path),H_sha256=expected,W_sha256=digest(path/'W_AO.h5'),splits=splits,
  original_test_record=json.loads((path/'evaluation.json').read_text()),windows=windows,
  max_metric_orthogonality_error=norm,max_AO_Ritz_vs_exported_H_eV=max(herror),
  direct_AO_Ritz_errors=compare(reference,ritz,ao.ef),
  forced_mask_RMS_floor_meV=float(1000*np.sqrt(np.mean(np.array(bnd)**2))),
  mean_target_subspace_coverage=float(np.mean(pop[:,4:18].sum(axis=1)/14)),
  per_target_band_mean_coverage=pop[:,4:18].mean(axis=0).tolist(),
  largest_outside_components=[dict(band_zero_based=int(i),mean_weight=float(outside_mean[i]),energy_range_eV=[float(min(s[0][i] for s in states)),float(max(s[0][i] for s in states))]) for i in np.argsort(outside_mean)[::-1][:8]],
  shell_weights=[dict(shell=g['id'],model=float(selected_shell[np.array(g['indices'])-1].sum()),ideal_target=float(target_shell[np.array(g['indices'])-1].sum())) for g in groups],
  actual_model_overlap={m:dict(maximum=max(v),p95=float(np.percentile(v,95)),fraction_over_1_plus_1e_minus6=float(np.mean(np.array(v)>1+1e-6)),worst=worst[m]) for m,v in sigma.items()},
  new_blind_opened=False,note='Original 200-point historical test only; no new meta-agent blind evaluation. No fitted models or overlap algorithms changed.')
 dump(a.output,result)
 print(json.dumps(dict(split_RMS_meV={n:x['all_target']['RMS_meV'] for n,x in splits.items()},
  target_coverage=result['mean_target_subspace_coverage'],overlaps=result['actual_model_overlap'],h_error=max(herror)),indent=2))

if __name__=='__main__':main()
