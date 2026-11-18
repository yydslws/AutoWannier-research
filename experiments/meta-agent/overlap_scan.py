"""Read-only comparison of historical left-center and midpoint overlaps, no MLWF."""
import argparse
import itertools
import json
import os
from pathlib import Path
import time
import numpy as np
import scipy.linalg as la
from catalog import shells
from metrics import AO
from prepare import dump,digest,REQUIRED

MODES=('original_left_2pi','left_correct_units','midpoint')


def inverse_half(s):
    vals,vecs=la.eigh((s+s.conj().T)/2)
    if vals[0]<=0:raise ValueError('Non-positive AO metric')
    return (vecs/np.sqrt(vals))@vecs.conj().T,vals,vecs


def matrix(mode,si,sj,sm,phase):
    if mode=='original_left_2pi':return phase[0][:,None]*sj
    if mode=='left_correct_units':return phase[1][:,None]*sj
    return phase[2][:,None]*sm*phase[2][None,:]


def directions(ao):
    v=ao.B[:2,:2];sign=1 if np.linalg.norm(v[:,0]+v[:,1])<np.linalg.norm(v[:,0]-v[:,1]) else -1
    return [(1,0),(0,1),(-1,0),(0,-1),(1,sign),(-1,-sign)]


def weights(v,groups):
    w=abs(v)**2
    return sorted([dict(shell=g['id'],weight=float(w[np.array(g['indices'])-1].sum())) for g in groups],key=lambda x:-x['weight'])


def scan(inputs,out,n,query_mesh=None):
    started=time.monotonic();ao=AO(inputs);groups=shells(inputs)
    pos=np.repeat(np.loadtxt(inputs/'site_positions.dat'),ao.counts,axis=1)
    qn=query_mesh or n
    queries=np.array(list(itertools.product(np.arange(qn)/qn,np.arange(qn)/qn,[0.])))
    cache={}
    def point(k):
        k=np.mod(k,1);key=tuple(np.round(k,12))
        if key not in cache:
            ph=np.exp(2j*np.pi*(ao.r@k));s=np.einsum('r,rij->ij',ph,ao.s);s=(s+s.conj().T)/2
            inv,sv,su=inverse_half(s)
            h=np.einsum('r,rij->ij',ph,ao.h);h=(h+h.conj().T)/2
            energies,q=la.eigh(inv@h@inv)
            cache[key]=(s,inv,sv,su,energies,inv@q[:,4:18])
        return cache[key]
    records={(m,space):[] for m in MODES for space in ('full_AO','common_eigenbands')}
    spread={key:0. for key in records}
    dirs=directions(ao)
    bs=[ao.B[:2,:2]@np.array(d)/n for d in dirs]
    stencil=np.array([[b[0]**2,b[1]**2,b[0]*b[1]] for b in bs]).T
    stencil_weights=la.lstsq(stencil,np.array([1.,1.,0.]))[0]
    if np.min(stencil_weights)<-1e-12 or not np.allclose(stencil@stencil_weights,[1.,1.,0.]):
        raise ValueError('Invalid physical finite-difference stencil')
    worst={};reverse={m:0. for m in MODES};min_metric=float('inf');max_condition=0.
    for direction,stencil_weight in zip(dirs,stencil_weights):
        delta=np.array([direction[0]/n,direction[1]/n,0.]);b=ao.B[:2,:2]@delta[:2]
        dot=b@pos[:2];phase=[np.exp(-2j*np.pi*dot),np.exp(-1j*dot),np.exp(-.5j*dot)]
        for k in queries:
            si,ai,sv,su,ei,ci=point(k);sj,aj,svj,suj,ej,cj=point(k+delta)
            min_metric=min(min_metric,float(sv[0]));max_condition=max(max_condition,float(sv[-1]/sv[0]))
            sm=np.einsum('r,rij->ij',np.exp(2j*np.pi*(ao.r@(k+delta/2))),ao.s)
            # Recompute the actual reverse link at its independently unwrapped midpoint.
            # Do not manufacture reciprocity by assigning sm_reverse = sm.conj().T.
            reverse_mid=np.mod(k+delta,1)-delta/2
            sm_reverse=np.einsum('r,rij->ij',np.exp(2j*np.pi*(ao.r@reverse_mid)),ao.s)
            for mode in MODES:
                m=matrix(mode,si,sj,sm,phase);t=ai@m@aj
                rev=matrix(mode,sj,si,sm_reverse,[p.conj() for p in phase])
                reverse[mode]=max(reverse[mode],float(la.norm(t-(aj@rev@ai).conj().T)/max(1.,la.norm(t))))
                for space,normalized in [('full_AO',t),('common_eigenbands',ci.conj().T@m@cj)]:
                    singular=la.svdvals(normalized);value=float(singular[0]);key=(mode,space)
                    records[key].append(value)
                    spread[key]+=float(stencil_weight*(normalized.shape[0]-np.sum(singular**2))/len(queries))
                    if key not in worst or value>worst[key]['max_singular_value']:
                        u,s,vh=la.svd(normalized)
                        lv=u[:,0] if space=='full_AO' else su@np.diag(np.sqrt(sv))@su.conj().T@ci@u[:,0]
                        rv=vh.conj().T[:,0] if space=='full_AO' else suj@np.diag(np.sqrt(svj))@suj.conj().T@cj@vh.conj().T[:,0]
                        ablation=[]
                        if space=='full_AO':
                            for g in groups:
                                keep=np.array(sorted(set(range(si.shape[0]))-{i-1 for i in g['indices']}))
                                ii=np.ix_(keep,keep);aa,_,_=inverse_half(si[ii]);bb,_,_=inverse_half(sj[ii])
                                ablation.append(dict(removed_shell=g['id'],remaining_AO=len(keep),max_singular_value=float(la.svdvals(aa@m[ii]@bb)[0])))
                        worst[key]=dict(max_singular_value=value,k=k.tolist(),neighbor_delta=delta.tolist(),
                            left_lowdin_weights=weights(lv,groups),right_lowdin_weights=weights(rv,groups),
                            metric_min_eigenvalue=float(sv[0]),metric_condition=float(sv[-1]/sv[0]),
                            metric_soft_mode_weights=weights(su[:,0],groups),shell_removal_at_this_link=ablation)
        dump(out/'progress.json',dict(neighbor_mesh=n,query_mesh=qn,direction=direction,elapsed_seconds=time.monotonic()-started))
    rows={}
    for (mode,space),v in records.items():
        rows.setdefault(mode,{})[space]=dict(maximum=max(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),
            fraction_over_1_plus_1e_minus6=float(np.mean(np.array(v)>1+1e-6)),links=len(v),worst=worst[(mode,space)],
            gauge_invariant_spread_Ang2=spread[(mode,space)],rescaled_max_excess=(max(v)-1)*n*n)
    result=dict(neighbor_mesh=n,query_mesh=qn,full_grid_scan=qn==n,results=rows,
        reverse_adjoint_relative_max=reverse,min_metric_eigenvalue=min_metric,max_metric_condition=max_condition,
        elapsed_seconds=time.monotonic()-started,input_sha256={name:digest(inputs/name) for name in REQUIRED},
        notes=['original_left_2pi is literal 1278e092; left_correct_units fixes only duplicate 2pi',
               'Full AO and common eigenband spaces differ from a fitted 14-Wannier subspace',
               'Shell radial ordinal alone does not establish diffuseness',
               'Shell-removal results apply only at the recorded worst link, not a new full scan'])
    dump(out/f'grid-{n}-query-{qn}.json',result)
    print(n,qn,{m:{s:r['maximum'] for s,r in v.items()} for m,v in rows.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mesh',type=int,nargs='+',default=[12,24,48,96]);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for n in args.mesh:
        q=12 if n==96 else n
        if (args.output/f'grid-{n}-query-{q}.json').exists():raise SystemExit('Refusing to overwrite an existing scan')
        scan(args.inputs,args.output,n,q)
