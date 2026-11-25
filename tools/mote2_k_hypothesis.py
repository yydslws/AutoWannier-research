"""Fixed-13-band mesh and full-BZ anchor test; development data only."""
import argparse, os, sys, time, csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,digest,metrics,choose_omega,SEEDS
from workflow.run import Server,sha,CONSTRAINTS
from tools.evaluation import Model

def register(out):
    data=out.parent; old=data/'mote2-final24-dev-diagnosis-20261125'
    reg=load(old/'registration.json');cfg=reg['config']
    assert cfg['num_wann']==cfg['common_target_count']==13
    out.mkdir(exist_ok=False)
    dump(out/'registration.json',dict(development_only=True,inputs=reg['inputs'],input_sha256=reg['input_sha256'],config=cfg,
         meshes=[16,18,20,21,22,24],seeds=SEEDS,selection='minimum finite Omega including unconverged endpoints',
         baseline24=reg['original'],historical16=load(data/'mote2-anchor-dev-20261125/registration.json')['models']['same_target16']))
    c=np.load(old/'development-reference.npz');np.savez_compressed(out/'development-reference.npz',k=c['k'],reference=c['reference'])
    assert c['reference'].shape==(224,13)
    for n in [16,18,20,21,22,24]:dump(out/f'config-{n}.json',dict(cfg,kmesh=[n,n,1]))

def run(out,mesh,seed,arm):
    reg=load(out/'registration.json');cfg=load(out/f'config-{mesh}.json')
    if arm=='anchor':
        a=load(out/'anchor-audit.json')['selected'];cfg.update(scdm_fixed_anchor_index=a['anchor_index'],scdm_fixed_columns=a['columns'])
    cfg['mlwf_initial_global_seed']=seed
    folder=out/arm/str(mesh)/str(seed);folder.mkdir(parents=True,exist_ok=False);dump(folder/'config.json',cfg)
    r=dict(mesh=mesh,arm=arm,seed=seed,output=str(folder),failed=True,config_sha256=digest(cfg));server=None;t=time.monotonic()
    try:
        for name,h in reg['input_sha256'].items():assert sha(Path(reg['inputs'])/name)==h
        server=Server(reg['inputs'],folder/'config.json',os.environ['AW_JULIA'],folder/'solver.log')
        ans=server.invoke(cfg,folder/'model',timeout=14400)
        if not ans['success']:raise RuntimeError(ans['error'])
        rep=ans['report'];dump(folder/'report.json',rep)
        assert all(np.isfinite(rep[k]) and 0<=rep[k]<1e-8 for k in CONSTRAINTS)
        assert np.isfinite(rep['Omega']) and np.isfinite(rep['MLWF_projected_gradient_inf'])
        c=np.load(out/'development-reference.npz');pred=Model(folder/'model',mesh=mesh).bands(c['k']);assert pred.shape==c['reference'].shape
        np.savez_compressed(folder/'development.npz',prediction=pred)
        r.update(failed=False,Omega=rep['Omega'],gradient=rep['MLWF_projected_gradient_inf'],converged=rep['MLWF_converged'],
                 mlwf_seconds=rep['MLWF_seconds'],stop=rep['MLWF_stop_reason'],development=metrics(c['reference'],pred,cfg['fermi_level']),
                 endpoint_sha256={n:sha(folder/'model'/n) for n in ['H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json']})
    except Exception as ex:r['error']=str(ex)
    finally:
        if server:server.close()
    r['total_seconds']=time.monotonic()-t;dump(folder/'receipt.json',r);print(r,flush=True)
    if r['failed']:raise RuntimeError(r['error'])

def report(out):
    rows=[];summary=[]
    for arm,meshes in [('mesh',[16,18,20,21,22,24]),('anchor',[24])]:
        for n in meshes:
            paths=[out/arm/str(n)/str(s)/'receipt.json' for s in SEEDS]
            if not all(p.exists() for p in paths):continue
            rr=[load(p) for p in paths];chosen=choose_omega(rr)
            for i,r in enumerate(rr):
                d=r.get('development',{});rows.append(dict(arm=arm,mesh=n,contains_K=n%3==0,seed=r['seed'],selected=i==chosen,failed=r['failed'],
                    Omega=r.get('Omega'),gradient=r.get('gradient'),converged=r.get('converged'),target_RMS_meV=d.get('all_target',{}).get('RMS_meV'),
                    Ef_pm2_RMS_meV=d.get('Ef_pm2',{}).get('RMS_meV'),error=r.get('error')))
            if chosen is not None:summary.append(next(r for r in rows if r['arm']==arm and r['mesh']==n and r['selected']))
    for name,rr in [('seeds.csv',rows),('selected.csv',summary)]:
        if rr:
            with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    dump(out/'analysis.json',dict(development_only=True,seeds=rows,selected=summary,complete=len(rows)==28))
    print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run','report']);p.add_argument('--output',type=Path,required=True);p.add_argument('--mesh',type=int);p.add_argument('--seed',type=int);p.add_argument('--arm',default='mesh',choices=['mesh','anchor']);a=p.parse_args()
    if a.action=='register':register(a.output)
    elif a.action=='run':run(a.output,a.mesh,a.seed,a.arm)
    else:report(a.output)
