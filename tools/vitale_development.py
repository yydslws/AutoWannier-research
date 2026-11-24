"""Projectability erfc recipe on training inputs; development scoring only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import os
from pathlib import Path
import sys
import threading
import time
import numpy as np
import scipy.linalg as la
from scipy.optimize import least_squares
from scipy.special import erfc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.ao_target_coverage import MINIMAL,shells,label
from tools.evaluation import AO,Model
from workflow.prepare import TRAIN
from workflow.selection import load,dump,capacity,choose_omega,metrics,SEEDS
from workflow.run import Server,CONSTRAINTS,sha
from workflow.configuration import preset


def projectability(ao,ids):
    energies=[]; projected=[]
    for k in TRAIN:
        phase=np.exp(2j*np.pi*ao.r@k)
        h,s=[np.einsum('r,rij->ij',phase,a) for a in (ao.h,ao.s)]
        assert abs(h-h.conj().T).max()<1e-6 and abs(s-s.conj().T).max()<1e-7
        h,s=(h+h.conj().T)/2,(s+s.conj().T)/2
        e,c=la.eigh(h,s)
        x=(s@c)[ids];p=np.sum(x.conj()*la.solve(s[np.ix_(ids,ids)],x,assume_a='pos'),axis=0).real
        assert p.min()>-1e-8 and p.max()<1+1e-8
        energies.append(e);projected.append(np.clip(p,0,1))
    return np.array(energies),np.array(projected)


def fit_erfc(e,p):
    """Unbinned equal-state least squares, positive sigma, deterministic train-only starts."""
    x=e.ravel();y=p.ravel();width=float(np.ptp(x));assert width>0
    bounds=([x.min()-width,np.log(width*1e-7)],[x.max()+width,np.log(width*10)])
    fits=[]
    for quantile in (.25,.5,.75):
        for fraction in (.05,.2,.5):
            r=least_squares(lambda v:.5*erfc((x-v[0])/np.exp(v[1]))-y,
                [np.quantile(x,quantile),np.log(width*fraction)],bounds=bounds,
                ftol=1e-11,xtol=1e-11,gtol=1e-9,max_nfev=2000)
            fits.append(r)
    good=[r for r in fits if r.success and np.isfinite(r.fun).all()]
    if not good:raise ValueError('No converged erfc fit')
    r=min(good,key=lambda r:np.dot(r.fun,r.fun));mu,sigma=float(r.x[0]),float(np.exp(r.x[1]))
    if np.any(r.active_mask):raise ValueError('erfc optimum hit fit bounds')
    return dict(mu_fit_eV=mu,sigma_fit_eV=sigma,RMSE=float(np.sqrt(np.mean(r.fun**2))),
        state_count=len(x),energy_range_eV=[float(x.min()),float(x.max())],
        successful_starts=len(good),optimizer_message=str(r.message),fit_method='unbinned equal-state nonlinear least squares; 9 deterministic starts')


def run(mat,base,out,workers):
    meta=load(base/'registration.json')['materials'][mat];pre=Path(meta['inputs'])
    for name,expected in meta['input_sha256'].items():assert sha(pre/name)==expected
    dest=out/mat;dest.mkdir(parents=True,exist_ok=False)
    ao=AO(pre);assert not ao.spinful
    groups=shells(ao,pre);minimal=[k for k in groups if (k[1],k[2]) in MINIMAL[k[0]]]
    ids=sorted(i for k in minimal for i in groups[k]);nw=len(ids)
    e,p=projectability(ao,ids);offset,count=meta['target_offset'],meta['target_count'];assert nw>=count
    fit=fit_erfc(e[:,offset:],p[:,offset:])
    upper,steps,error=capacity(e,meta['L']-.1,float(ao.ef),nw)
    if error:raise ValueError(error)
    # Use the original expanded pool and automatic anchor; no scan winner enters the recipe.
    presets=load(ROOT/'experiments/final-validation/configs'/f'{mat}.json')
    cfg=preset(presets,'expanded')
    cfg.update(num_wann=nw,common_target_offset=offset,common_target_count=count,
        scdm_exclude_bands=offset,scdm_mu=fit['mu_fit_eV'],scdm_sigma=fit['sigma_fit_eV'],
        scdm_frozen_bounds=[meta['L']-.1-float(ao.ef),upper],mlwf_seconds=3600.,
        mlwf_initial_global_seed=SEEDS[0])
    assert len(cfg['scdm_column_pool'])>=nw
    dump(dest/'solver-config.json',cfg)
    qpath=ROOT/'experiments/final-validation/configs'/('development-new224.json' if meta['new_material'] else 'development-old224.json')
    q=np.array(load(qpath));ref=ao.bands(q)[:,offset:offset+count]
    np.savez_compressed(dest/'projectability.npz',energies_eV=e,projectability=p,kpoints=TRAIN,AO_indices_0based=ids)
    dump(dest/'fit.json',dict(**fit,minimal_AOs=nw,minimal_shells=[label(k) for k in minimal],
        projection='p=(SC)_I dagger S_II inverse (SC)_I',fit_band_offset=offset,
        excluded_semicore=True,energy_reference='absolute eV',input_sha256=meta['input_sha256']))
    dump(dest/'protocol.json',dict(development_only=True,target_offset=offset,target_count=count,
        num_wann=nw,kappas=[3,2,4],seeds=SEEDS,development_sha256=sha(qpath),
        pool_source='original expanded preset',capacity_steps=steps,base_config=cfg))
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.5));x=e[:,offset:].ravel()-ao.ef;y=p[:,offset:].ravel()
    ax.scatter(x,y,s=2,alpha=.18,rasterized=True)
    line=np.linspace(x.min(),x.max(),1000)
    ax.plot(line,.5*erfc((line+ao.ef-fit['mu_fit_eV'])/fit['sigma_fit_eV']),color='black',label='erfc fit')
    for k,color in [(2,'tab:blue'),(3,'tab:orange'),(4,'tab:green')]:ax.axvline(fit['mu_fit_eV']-k*fit['sigma_fit_eV']-ao.ef,color=color,ls='--',label=f'mu, kappa={k}')
    ax.set(xlabel='Energy - Ef (eV)',ylabel='Projectability p',title=f'{mat}, {nw} minimal valence AOs',ylim=(-.03,1.03));ax.legend();fig.tight_layout();fig.savefig(dest/'projectability-fit.png',dpi=180);fig.savefig(dest/'projectability-fit.pdf');plt.close(fig)
    local=threading.local();servers=[];lock=threading.Lock()
    def solve(task):
        k,seed=task;c=copy.deepcopy(cfg);c.update(scdm_mu=fit['mu_fit_eV']-k*fit['sigma_fit_eV'],mlwf_initial_global_seed=seed)
        folder=dest/f'kappa{k}'/str(seed);folder.mkdir(parents=True);dump(folder/'config.json',c)
        row=dict(kappa=k,seed=seed,failed=True,output=str(folder),converged=False);start=time.monotonic()
        try:
            if getattr(local,'server',None) is None:
                local.server=Server(pre,dest/'solver-config.json',os.environ['AW_JULIA'],dest/f'solver-{threading.get_ident()}.log')
                with lock:servers.append(local.server)
            ans=local.server.invoke(c,folder/'model')
            if not ans['success']:raise RuntimeError(ans['error'])
            r=ans['report']
            if not all(np.isfinite(r[t]) and 0<=r[t]<1e-8 for t in CONSTRAINTS):raise ValueError('Endpoint constraints failed')
            if not np.isfinite(r['Omega']) or not np.isfinite(r['MLWF_projected_gradient_inf']):raise ValueError('Nonfinite endpoint')
            pred=Model(folder/'model',mesh=16).bands(q)[:,:count]
            row.update(failed=False,Omega=r['Omega'],converged=r['MLWF_converged'],gradient=r['MLWF_projected_gradient_inf'],
                stop=r['MLWF_stop_reason'],mlwf_seconds=r['MLWF_seconds'],constraints={t:r[t] for t in CONSTRAINTS},development=metrics(ref,pred,ao.ef))
        except Exception as ex:
            row['error']=str(ex)
            s=getattr(local,'server',None)
            if s and (isinstance(ex,TimeoutError) or s.p.poll() is not None):s.close();local.server=None
        row['total_seconds']=time.monotonic()-start;dump(folder/'receipt.json',row);print(mat,k,seed,row.get('development',row.get('error')),flush=True);return row
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(solve,[(k,s) for k in [3,2,4] for s in SEEDS]))
        selected={}
        for k in [3,2,4]:
            rr=[r for r in rows if r['kappa']==k];i=choose_omega(rr)
            selected[str(k)]=dict(failed=i is None,receipt=None if i is None else rr[i])
        dump(dest/'result.json',dict(development_only=True,fit=fit,num_wann=nw,target_count=count,rows=rows,selected=selected))
    finally:
        for s in servers:
            if not s.log.closed:s.close()

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('material');a.add_argument('--base',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--workers',type=int,default=8);v=a.parse_args();run(v.material,v.base,v.output,v.workers)
