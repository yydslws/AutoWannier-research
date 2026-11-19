"""Compare exact/midpoint matrices on original AO and fitted spaces, no optimization."""
import argparse
import itertools
import json
import os
from pathlib import Path
import h5py
import numpy as np
import scipy.linalg as la
from metrics import AO
from evaluation import read_complex
from exact_preflight import load_archive
from prepare import dump,digest
from overlap_scan import inverse_half


def one_step(U,energies,links,weights,windows):
    residual=[]
    floor,cap=windows['outer'];fu=windows['frozen_upper_eV']
    for i,e in enumerate(energies):
        active=(e>floor)&(e<=cap+1e-10);frozen=active&(e<=fu)
        frozen[np.array(windows['capacity_removed_1based'][i],dtype=int)-1]=False
        fi=np.flatnonzero(frozen);ci=np.flatnonzero(active&~frozen);nf=len(fi)
        q=np.zeros_like(U[i]);q[fi,np.arange(nf)]=1
        if nf<14:
            z=np.zeros((len(ci),len(ci)),complex)
            for d,weight in enumerate(weights):
                j,m=links[i][d];v=m[ci,:]@U[j];z+=weight*(v@v.conj().T)
            z=.5*z/sum(weights)+.5*(U[i][ci,:]@U[i][ci,:].conj().T)
            _,vectors=la.eigh((z+z.conj().T)/2,subset_by_index=[len(ci)-(14-nf),len(ci)-1])
            q[ci,nf:]=vectors
        residual.append(float(la.norm(q@q.conj().T-U[i]@U[i].conj().T)))
    return max(residual)


def main():
 p=argparse.ArgumentParser();p.add_argument('--incoming',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise SystemExit('Refusing overwrite')
 base=Path(os.environ['AW_DATA'])/'meta-agent';inputs=base/'inputs/ZrS2';ao=AO(inputs)
 model=a.incoming/'source/share/lws/projects/autowannier/control/ablation-20261111/outputs/T2-ZrS2-search-202611113/36035/t0082'
 with h5py.File(model/'W_AO.h5') as f:W=read_complex(f['W_AO']).transpose(0,2,1)
 windows=json.loads((model/'report.json').read_text())['windows']
 with h5py.File(a.cache) as f:
  rr=f['R'][:];bb=f['b'][:];I=f['I_re'][:]+1j*f['I_im'][:];I0=f['I0_re'][:]+1j*f['I0_im'][:]
  metadata=json.loads(f['metadata_json'][()].decode() if isinstance(f['metadata_json'][()],bytes) else f['metadata_json'][()])
 for name,sha in metadata['files'].items():
  if digest(inputs/name)!=sha:raise ValueError('Cache input fingerprint mismatch')
 for species,path in json.loads((a.cache.parent/'config.json').read_text())['pao_files'].items():
  if digest(Path(path))!=metadata['pao_sha256'][species]:raise ValueError('PAO fingerprint changed')
 ks=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
 states=[];zero_errors=[]
 for k in ks:
  phase=np.exp(2j*np.pi*(ao.r@k));s=np.einsum('r,rij->ij',phase,ao.s);s=(s+s.conj().T)/2
  h=np.einsum('r,rij->ij',phase,ao.h);h=(h+h.conj().T)/2;e,c=la.eigh(h,s);ai,_,_=inverse_half(s)
  sz=np.einsum('r,rij->ij',np.exp(2j*np.pi*(rr@k)),I0)
  zero_errors.append(float(la.norm(ai@(sz-s)@ai,2)));states.append((s,ai,e,c))
 directions=np.rint((np.linalg.solve(ao.B,bb.T)*12).T).astype(int)
 stencil=np.array([[b[0]**2,b[1]**2,b[0]*b[1]] for b in bb]).T
 weights=la.lstsq(stencil,np.array([1.,1.,0.]))[0]
 if min(weights)<-1e-12 or not np.allclose(stencil@weights,[1.,1.,0.]):raise ValueError('Bad stencil')
 pos=np.repeat(np.loadtxt(inputs/'site_positions.dat'),ao.counts,axis=1)
 data={m:{space:[] for space in ['full_AO','ideal_target','historical_model']} for m in ['exact_PAO','midpoint']}
 cross_error=[];links={m:[[] for k in ks] for m in data};omega={m:{s:0. for s in data[m]} for m in data}
 exact_forward={};worst={};metric_errors=[]
 for i,k in enumerate(ks):
  si,ai,e,ci=states[i]
  for d,(step,b,weight) in enumerate(zip(directions,bb,weights)):
   delta=step/12;j=((i//12+step[0])%12)*12+(i%12+step[1])%12
   sj,aj,ej,cj=states[j]
   exact=np.einsum('r,rij->ij',np.exp(2j*np.pi*(rr@(k+delta))),I[d])
   phase=np.exp(-.5j*(b[:2]@pos[:2]));sm=np.einsum('r,rij->ij',np.exp(2j*np.pi*(ao.r@(k+delta/2))),ao.s)
   midpoint=phase[:,None]*sm*phase[None,:]
   cross_error.append(float(la.norm(ai@(exact-midpoint)@aj,2)))
   exact_forward[(i,d)]=exact
   for name,x in [('exact_PAO',exact),('midpoint',midpoint)]:
    links[name][i].append((j,ci.conj().T@x@cj))
    matrices=dict(full_AO=ai@x@aj,ideal_target=ci[:,4:18].conj().T@x@cj[:,4:18],historical_model=W[i].conj().T@x@W[j])
    for space,m in matrices.items():
     singular=la.svdvals(m);value=float(singular[0]);data[name][space].append(value)
     omega[name][space]+=float(weight*(m.shape[0]-np.sum(singular**2))/len(ks))
     key=name+'/'+space
     if key not in worst or value>worst[key]['value']:worst[key]=dict(value=value,k=k.tolist(),delta=delta.tolist())
 reverse_error=0.
 for (i,d),m in exact_forward.items():
  step=directions[d];j=((i//12+step[0])%12)*12+(i%12+step[1])%12
  rev=int(np.flatnonzero(np.all(directions==-step,axis=1))[0])
  reverse_error=max(reverse_error,float(la.norm(states[i][1]@(m-exact_forward[(j,rev)].conj().T)@states[j][1],2)))
 rows={name:{space:dict(maximum=max(v),p95=float(np.percentile(v,95)),fraction_over_1_plus_1e_minus6=float(np.mean(np.array(v)>1+1e-6)),
     gauge_invariant_spread_Ang2=omega[name][space],worst=worst[name+'/'+space]) for space,v in spaces.items()} for name,spaces in data.items()}
 U=[state[3].conj().T@state[0]@w for state,w in zip(states,W)]
 residual={name:one_step(U,[s[2] for s in states],ll,weights,windows) for name,ll in links.items()}
 dump(a.output,dict(results=rows,normalized_b0_metric_max_error=max(zero_errors),
    normalized_exact_midpoint_link_difference_max=max(cross_error),normalized_exact_reverse_max_error=reverse_error,
    constrained_SMV_one_step_projector_residual=residual,cache_sha256=digest(a.cache),model_H_sha256=digest(model/'H_k_wann.h5'),
    no_optimization_performed=True,new_blind_opened=False,
    limitations=['Standalone PAO quadrature on supplied R support; compare b=0 errors before judging tiny singular-value excess',
                 'One-step residual diagnoses stationarity, not the attainable band accuracy after reoptimization']))
 print(json.dumps(dict(results=rows,b0_error=max(zero_errors),one_step=residual),indent=2))

if __name__=='__main__':main()
