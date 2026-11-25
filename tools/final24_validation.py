"""Preregistered 26-material 24x24 rule, freeze, and exclusive once-only scoring."""
import argparse
import copy
import datetime
import os
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,digest,metrics,capacity,choose_error,choose_omega,SEEDS,SEARCH_SEED
from workflow.run import ROOT,Server,sha,CONSTRAINTS
from tools.evaluation import AO,Model

HOLDOUT_SEED=2026112507241000

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def register(data,out):
    out.mkdir(parents=True,exist_ok=False)
    previous=load(data/'mesh-density-dev-20261125/registration.json')['materials']
    projections={r['material']:r for r in load(ROOT/'experiments/final-validation/projectability-rule/projection-orbitals.json')}
    rows={}
    for m,v in previous.items():
        row=copy.deepcopy(v);row.pop('scan',None)
        if m in projections:
            p=projections[m];assert (p['target_offset'],p['target_count'])==(v['target_offset'],v['target_count'])
            row['projection_indices_0based']=[i-1 for i in p['AO_indices_1based']]
        else:
            meta=load(Path(v['scan_result']).parent/'run.json')
            row['projection_indices_0based']=meta['capacity_rule']['AO_indices_0based']
        baseline=load(v['scan_result'])
        row['baseline']=baseline
        row['baseline_selected_configs']={}
        for metric,s in baseline['selected'].items():
            if not s['failed']:
                row['baseline_selected_configs'][metric]=load(Path(s['receipt']['output'])/'config.json')
        rows[m]=row
    dump(out/'registration.json',dict(created_utc=now(),materials=rows,holdout_seed=HOLDOUT_SEED,
        protocol_sha256=sha(ROOT/'experiments/final-validation/final24-rule/README.md'),
        source_commit=os.popen('git -C '+str(ROOT)+' rev-parse HEAD').read().strip(),holdout_generated=False))


def run(out,material,workers):
    started=time.monotonic();meta=load(out/'registration.json')['materials'][material]
    folder=out/'runs'/material;folder.mkdir(parents=True,exist_ok=False)
    pre=Path(meta['inputs'])
    for name,expected in meta['input_sha256'].items():assert sha(pre/name)==expected
    ao=AO(pre)
    import workflow.prepare as prep
    prep.TRAIN=np.array([[i/24,j/24,0.] for i in range(24) for j in range(24)])
    en,weight=prep.training(ao);o,n=meta['target_offset'],meta['target_count']
    L,U=float(en[:,o:o+n].min()),float(en[:,o:o+n].max());W=U-L
    projection=float(weight[meta['projection_indices_0based'],o+n-1].sum());scan=projection<.25
    base=dict(meta['config'],kmesh=[24,24,1],scdm_mu=U-.1*W,scdm_sigma=.2*W)
    base.pop('mlwf_initial_global_seed',None)
    cs=[]
    for extra in ([0,1,2,4,6] if scan else [0]):
        frozen=en[:,o:] if base.get('scdm_frozen_clip_to_manifold',False) else en
        upper,steps,error=capacity(frozen,L-.1,ao.ef,n+extra)
        cfg=dict(base,num_wann=n+extra,scdm_frozen_bounds=[L-.1-ao.ef,upper if upper is not None else 3.6])
        if len(cfg['scdm_column_pool'])<n+extra:error='Column pool smaller than num_wann'
        if n+extra>en.shape[1]-o:error='Dimension exceeds input manifold'
        cs.append(dict(id=f'extra{extra}',config=cfg,error=error,capacity_steps=steps))
    dump(folder/'prediction.json',dict(created_utc=now(),training_mesh=[24,24,1],L=L,U=U,W=W,
        highest_target_band_mean=projection,threshold=.25,scan=scan,projection_indices_0based=meta['projection_indices_0based'],
        target_offset=o,target_count=n,input_sha256=meta['input_sha256'],holdout_generated=False))
    dump(folder/'candidates.json',cs)
    q=np.array(meta['development_points']);ref=ao.bands(q)[:,o:o+n]
    np.savez_compressed(folder/'development-reference.npz',k=q,reference=ref)
    preparation_seconds=time.monotonic()-started
    local=threading.local();servers=[];lock=threading.Lock()
    def solve(cfg,where,seed,label):
        where.mkdir(parents=True,exist_ok=False);c=dict(cfg,mlwf_initial_global_seed=seed)
        dump(where/'config.json',c);r=dict(label=label,seed=seed,output=str(where),failed=True,converged=False,config_sha256=digest(c))
        t=time.monotonic()
        try:
            if getattr(local,'server',None) is None:
                local.server=Server(pre,where/'config.json',os.environ['AW_JULIA'],folder/f'solver-{threading.get_ident()}.log')
                with lock:servers.append(local.server)
            answer=local.server.invoke(c,where/'model')
            if not answer['success']:raise RuntimeError(answer['error'])
            report=answer['report']
            assert all(np.isfinite(report[k]) and 0<=report[k]<1e-8 for k in CONSTRAINTS)
            assert np.isfinite(report['Omega']) and np.isfinite(report['MLWF_projected_gradient_inf'])
            pred=Model(where/'model',mesh=24).bands(q)[:,:n]
            np.savez_compressed(where/'development.npz',prediction=pred)
            r.update(failed=False,converged=report['MLWF_converged'],Omega=report['Omega'],
                gradient=report['MLWF_projected_gradient_inf'],mlwf_seconds=report['MLWF_seconds'],
                stop=report['MLWF_stop_reason'],solver_seconds=answer['seconds'],development=metrics(ref,pred,ao.ef),
                endpoint_sha256={f:sha(where/'model'/f) for f in ['H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json']})
        except Exception as exc:
            r['error']=str(exc)
            s=getattr(local,'server',None)
            if s and (isinstance(exc,TimeoutError) or s.p.poll() is not None):
                s.close();local.server=None
        r['total_seconds']=time.monotonic()-t;dump(where/'receipt.json',r)
        print(material,label,seed,r.get('error',r.get('development')),flush=True)
        return r
    def screen(item):
        i,c=item
        if c['error']:
            r=dict(label=c['id'],failed=True,converged=False,error=c['error'],total_seconds=0.)
            dump(folder/'screen'/str(i)/'receipt.json',r);return r
        return solve(dict(c['config'],mlwf_seconds=600.),folder/'screen'/str(i),SEARCH_SEED,c['id'])
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            screened=list(pool.map(screen,enumerate(cs))) if scan else []
            choices={k:choose_error(screened,k) if scan else (0 if not cs[0]['error'] and (k=='all_target' or np.any(abs(ref-ao.ef)<=2)) else None) for k in ['all_target','Ef_pm2']}
            dump(folder/'choices.json',dict(created_utc=now(),indices=choices,screen_sha256=digest(screened)))
            configs={};keys={}
            for i in choices.values():
                if i is not None:
                    c=dict(cs[i]['config'],mlwf_seconds=3600.);key=digest(c);configs[key]=c;keys[i]=key
            tasks=[(key,c,seed) for key,c in configs.items() for seed in SEEDS]
            results=list(pool.map(lambda t:(t[0],solve(t[1],folder/'confirmation'/t[0]/str(t[2]),t[2],t[0])),tasks))
            confirmations={key:[r for k,r in results if k==key] for key in configs}
        selected={}
        for metric,i in choices.items():
            if i is None:selected[metric]=dict(failed=True,reason='No valid candidate / no reference states');continue
            rr=confirmations[keys[i]];index=choose_omega(rr)
            selected[metric]=dict(failed=index is None,candidate_index=i,candidate_id=cs[i]['id'],receipt=None if index is None else rr[index])
        attempts=screened+[r for rr in confirmations.values() for r in rr]
        result=dict(material=material,development_only=True,scan=scan,screen=screened,confirmations=confirmations,selected=selected,
            preparation_seconds=preparation_seconds,wall_seconds=time.monotonic()-started,total_attempt_seconds=sum(r['total_seconds'] for r in attempts),
            total_mlwf_seconds=sum(r.get('mlwf_seconds',0) for r in attempts),completed_utc=now())
        dump(folder/'result.json',result)
    finally:
        for s in servers:
            if not s.log.closed:s.close()


def baseline_attempts(result):
    # Historical final-validation names the screen "search"; controls excluded.
    search=result.get('screen',result.get('search',[]))
    if isinstance(search,dict):
        search=list(search.values())
    confirmations=result['confirmations'];rr=[]
    for group in confirmations.values():
        if isinstance(group,dict):
            group=group.get('receipts',group.get('seeds',group))
        if isinstance(group,dict):group=list(group.values())
        rr.extend(group)
    rows=list(search)+rr
    unique={}
    for r in rows:
        if not isinstance(r,dict):raise ValueError('Unknown historical attempt format')
        unique[r.get('output',digest(r))]=r
    return list(unique.values())


def freeze(out):
    assert not (out/'freeze.json').exists() and not (out/'holdout').exists()
    reg=load(out/'registration.json');files={str(out/'registration.json'):sha(out/'registration.json')};entries={}
    for name,expected in load(out/'source-sha256.json').items():
        p=out/'source'/name;assert sha(p)==expected;files[str(p)]=expected
    for m,meta in reg['materials'].items():
        folder=out/'runs'/m
        for f in ['prediction.json','candidates.json','choices.json','result.json']:
            files[str(folder/f)]=sha(folder/f)
        result=load(folder/'result.json');choices=load(folder/'choices.json')['indices'];cs=load(folder/'candidates.json')
        for metric,i in choices.items():
            if result['scan']:assert i==choose_error(result['screen'],metric)
        for rr in result['confirmations'].values():
            assert [r['seed'] for r in rr]==SEEDS
            si=choose_omega(rr)
            for r in rr:
                cpath=Path(r['output'])/'config.json';files[str(cpath)]=sha(cpath)
                rp=Path(r['output'])/'receipt.json';assert load(rp)==r;files[str(rp)]=sha(rp)
                c=load(cpath);assert digest(c)==r['config_sha256'];assert c['kmesh']==[24,24,1]
                if not r['failed']:
                    for name,expected in r['endpoint_sha256'].items():
                        p=Path(r['output'])/'model'/name;assert sha(p)==expected;files[str(p)]=expected
                for s in result['selected'].values():
                    if not s['failed'] and s['receipt']['output'] in [x['output'] for x in rr]:assert s['receipt']==rr[si]
        for source in [result,meta['baseline']]:
            for s in source['selected'].values():
                if s['failed']:continue
                r=s['receipt'];where=Path(r['output']);cp=where/'config.json';files[str(cp)]=sha(cp)
                for name,expected in r['endpoint_sha256'].items():
                    p=where/'model'/name;assert sha(p)==expected;files[str(p)]=expected
        for name,expected in meta['input_sha256'].items():
            p=Path(meta['inputs'])/name;assert sha(p)==expected;files[str(p)]=expected
        old=baseline_attempts(meta['baseline'])
        assert old and all('total_seconds' in r for r in old)
        entries[m]=dict(new=result,baseline_total_attempt_seconds=sum(r['total_seconds'] for r in old),
            baseline_total_mlwf_seconds=sum(r.get('mlwf_seconds',0) for r in old),baseline_attempts=len(old))
    dump(out/'freeze.json',dict(frozen_utc=now(),files=files,materials=entries,holdout_generated=False))


def score(out):
    f=load(out/'freeze.json');reg=load(out/'registration.json')
    for p,expected in f['files'].items():assert sha(p)==expected
    holdout=out/'holdout';holdout.mkdir(exist_ok=False)
    dump(holdout/'opened.json',dict(started_utc=now(),freeze_sha256=sha(out/'freeze.json'),once_only=True))
    rng=np.random.Generator(np.random.PCG64(reg['holdout_seed']));q=np.c_[rng.random((1000,2)),np.zeros(1000)]
    for mesh in [16,24]:assert not np.any(np.all(np.isclose(q[:,:2]*mesh,np.round(q[:,:2]*mesh),atol=1e-10,rtol=0),axis=1))
    for meta in reg['materials'].values():
        dev=np.array(meta['development_points']);assert not np.any(np.all(np.isclose(q[:,None,:2],dev[None,:,:2],atol=1e-10,rtol=0),axis=2))
    dump(holdout/'points.json',q.tolist());rows={}
    for m,meta in reg['materials'].items():
        t=time.monotonic();ao=AO(meta['inputs']);fullref=ao.bands(q);o,n=meta['target_offset'],meta['target_count']
        row=dict(material=m,new={},baseline={},common={},new_total_attempt_seconds=f['materials'][m]['new']['total_attempt_seconds'],
            new_wall_seconds=f['materials'][m]['new']['wall_seconds'],baseline_total_attempt_seconds=f['materials'][m]['baseline_total_attempt_seconds'])
        cache={};saved=dict(k=q,reference=fullref)
        for method,result,mesh in [('new',f['materials'][m]['new'],24),('baseline',meta['baseline'],16)]:
            for metric,s in result['selected'].items():
                if s['failed']:row[method][metric]=dict(failed=True);continue
                r=s['receipt'];where=Path(r['output']);c=load(where/'config.json');bo,bn=c['common_target_offset'],c['common_target_count']
                key=str(where)
                if key not in cache:cache[key]=Model(where/'model',mesh=mesh).bands(q)
                pred=cache[key];targetref=fullref[:,bo:bo+bn]
                row[method][metric]=dict(failed=False,metrics=metrics(targetref,pred[:,:bn],ao.ef),offset=bo,count=bn,
                    nw=c['num_wann'],seed=r['seed'],converged=r['converged'],output=key)
                saved[f'{method}_{metric}']=pred
        for metric in ['all_target','Ef_pm2']:
            a,b=row['new'][metric],row['baseline'][metric]
            if a['failed'] or b['failed']:row['common'][metric]=dict(failed=True);continue
            lo,hi=max(a['offset'],b['offset']),min(a['offset']+a['count'],b['offset']+b['count']);assert hi>lo
            row['common'][metric]=dict(failed=False,offset=lo,count=hi-lo,
                new=metrics(fullref[:,lo:hi],cache[a['output']][:,lo-a['offset']:hi-a['offset']],ao.ef),
                baseline=metrics(fullref[:,lo:hi],cache[b['output']][:,lo-b['offset']:hi-b['offset']],ao.ef))
        np.savez_compressed(holdout/f'{m}.npz',**saved)
        row['scoring_seconds']=time.monotonic()-t;rows[m]=row;dump(holdout/'materials'/f'{m}.json',row)
        print(m,'once-scored',flush=True)
    for p,expected in f['files'].items():assert sha(p)==expected
    dump(holdout/'results.json',dict(materials=rows,once_only=True,finished_utc=now(),points_sha256=sha(holdout/'points.json'),freeze_sha256=sha(out/'freeze.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run','freeze','score'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--material');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='register':register(a.data,a.output)
    elif a.action=='run':run(a.output,a.material,a.workers)
    elif a.action=='freeze':freeze(a.output)
    else:score(a.output)
