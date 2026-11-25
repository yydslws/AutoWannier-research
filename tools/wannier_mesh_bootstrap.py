"""Development-only AO Wannier Bloch-sum initialization on denser meshes."""
import argparse,os,sys,time,copy,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.ao_bloch_seed import prepare
from tools.evaluation import Model
from workflow.run import ROOT,Server,sha,CONSTRAINTS
from workflow.selection import load,dump,digest,metrics,SEEDS,choose_omega
DATA=Path('/home/public/dftcourse3/liwensheng/autowannier-data')

def register(out):
    out.mkdir(exist_ok=False,parents=True);old=DATA/'mote2-k-hypothesis-20261126';r=load(old/'registration.json')
    source=old/'mesh/16/2026112314';rec=load(source/'receipt.json');assert rec['converged']
    dump(out/'registration.json',dict(development_only=True,inputs=r['inputs'],input_sha256=r['input_sha256'],config=r['config'],source=str(source),source_receipt=rec,
          meshes=[20,22,24],gate='all three target meshes converged, abs(Omega-6)<0.5, development all-target RMS<1 meV',
          expansion='26 final24 all_target-selected configurations; report Ef_pm2 on same models; fixed configurations, no new scan; four fresh 16 seeds min converged Omega then one deterministic 24 run',seeds=SEEDS))
    c=np.load(old/'development-reference.npz');np.savez_compressed(out/'development-reference.npz',k=c['k'],reference=c['reference'])

def solve(pre,cfg,folder,reference,seed_source=None):
    folder.mkdir(parents=True,exist_ok=False);cfg=copy.deepcopy(cfg);t=time.monotonic();server=None
    row=dict(failed=True,output=str(folder),seed=cfg.get('mlwf_initial_global_seed'));n=cfg['kmesh'][0]
    try:
        if seed_source is not None:
            cfg.pop('mlwf_initial_global_seed',None);dest,audit=prepare(Path(seed_source)/'model',folder/'seed',n)
            cfg['mlwf_initial_ao_file']=str(dest);audit.update(source=str(seed_source),source_W_sha256=sha(Path(seed_source)/'model/W_AO.h5'),seed_sha256=sha(dest));dump(folder/'seed-provenance.json',audit)
        dump(folder/'config.json',cfg);row['config_sha256']=digest(cfg)
        server=Server(pre,folder/'config.json',os.environ['AW_JULIA'],folder/'solver.log');ready=time.monotonic()
        ans=server.invoke(cfg,folder/'model',timeout=14400)
        if not ans['success']:raise RuntimeError(ans['error'])
        rep=ans['report'];dump(folder/'report.json',rep)
        assert all(np.isfinite(rep[k]) and 0<=rep[k]<1e-8 for k in CONSTRAINTS)
        assert np.isfinite(rep['Omega']) and np.isfinite(rep['MLWF_projected_gradient_inf'])
        c=np.load(reference);pred=Model(folder/'model',mesh=n).bands(c['k'])[:,:c['reference'].shape[1]]
        met=metrics(c['reference'],pred,cfg['fermi_level']);np.savez_compressed(folder/'development.npz',prediction=pred)
        row.update(failed=False,Omega=rep['Omega'],Omega_initial=rep['Omega_initial'],converged=rep['MLWF_converged'],gradient=rep['MLWF_projected_gradient_inf'],
          mlwf_seconds=rep['MLWF_seconds'],solver_seconds=ans['seconds'],setup_seconds=ready-t,stop=rep['MLWF_stop_reason'],development=met,
          endpoint_sha256={f:sha(folder/'model'/f) for f in ['H_k_wann.h5','W_AO.h5','U_optimized.h5','disentangle-report.json']})
    except Exception as ex:row['error']=str(ex)
    finally:
        if server:server.close()
    row['total_seconds']=time.monotonic()-t;dump(folder/'receipt.json',row);print(row,flush=True);return row

def pilot(out,n):
    r=load(out/'registration.json')
    for name,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/name)==h
    for name,h in r['source_receipt']['endpoint_sha256'].items():assert sha(Path(r['source'])/'model'/name)==h
    cfg=dict(r['config'],kmesh=[n,n,1]);cfg.pop('mlwf_initial_global_seed',None)
    row=solve(r['inputs'],cfg,out/'pilot'/str(n),out/'development-reference.npz',r['source'])
    if row['failed']:raise RuntimeError(row['error'])

def gate(out):
    rows=[load(out/'pilot'/str(n)/'receipt.json') for n in [20,22,24]]
    passed=all(not r['failed'] and r['converged'] and abs(r['Omega']-6)<.5 and r['development']['all_target']['RMS_meV']<1 for r in rows)
    dump(out/'gate.json',dict(passed=passed,criterion=load(out/'registration.json')['gate'],rows=rows));return passed

def register_expansion(out):
    assert gate(out), 'MoTe2 pilot did not pass; expansion forbidden'
    meta=load(DATA/'mesh-density-dev-20261125/registration.json')['materials'];rows={}
    for m,v in meta.items():
        base=DATA/'final24-rule-validation-20261125/runs'/m;result=load(base/'result.json');selected=result['selected']['all_target'];assert not selected['failed']
        rec=selected['receipt'];cfg=load(Path(rec['output'])/'config.json');cfg.pop('mlwf_initial_global_seed',None)
        rr=next(group for group in result['confirmations'].values() if any(r['output']==rec['output'] for r in group))
        assert len(rr)==4
        for r in rr:
            c=load(Path(r['output'])/'config.json');c.pop('mlwf_initial_global_seed',None);assert c==cfg
        folder=out/'materials'/m;folder.mkdir(parents=True,exist_ok=False)
        c=np.load(base/'development-reference.npz');np.savez_compressed(folder/'development-reference.npz',k=c['k'],reference=c['reference'])
        rows[m]=dict(inputs=v['inputs'],input_sha256=v['input_sha256'],config=cfg,baseline=rec,baseline_seeds=rr,
          baseline_fixed_config_attempt_seconds=sum(r['total_seconds'] for r in rr),baseline_fixed_config_parallel_wall_estimate=max(r['total_seconds'] for r in rr),
          baseline_full_pipeline_attempt_seconds=result['total_attempt_seconds'],baseline_full_pipeline_wall_seconds=result['wall_seconds'])
    assert len(rows)==26
    dump(out/'expansion-registration.json',dict(development_only=True,metric='all_target selected configurations; Ef_pm2 secondary on same endpoint',materials=rows,seeds=SEEDS,
        coarse_selection='minimum Omega among converged valid endpoints; four fixed seeds; no resampling',timing='sum 4 coarse16 attempt seconds + one deterministic24 attempt; also measured stage wall, compare 4 final24 random attempts for selected configuration; full historical pipeline separately'))


def material(out,m):
    from concurrent.futures import ThreadPoolExecutor
    reg=load(out/'expansion-registration.json')['materials'][m];pre=Path(reg['inputs']);folder=out/'materials'/m;start=time.monotonic()
    for name,h in reg['input_sha256'].items():assert sha(pre/name)==h
    ref=folder/'development-reference.npz';cfg=reg['config']
    if m=='MoTe2':
        old=DATA/'mote2-k-hypothesis-20261126/mesh/16';coarse=[load(old/str(s)/'receipt.json') for s in SEEDS]
        for r in coarse:
            c=load(Path(r['output'])/'config.json');c.pop('mlwf_initial_global_seed',None);assert c==dict(cfg,kmesh=[16,16,1])
        fine=load(out/'pilot/24/receipt.json');chosen=min((r for r in coarse if r['converged'] and not r['failed']),key=lambda r:r['Omega'])
        wall=max(r['total_seconds'] for r in coarse)+fine['total_seconds'];reused=True
    else:
        def one(seed):
            return solve(pre,dict(cfg,kmesh=[16,16,1],mlwf_initial_global_seed=seed),folder/'coarse16'/str(seed),ref)
        with ThreadPoolExecutor(max_workers=4) as pool:coarse=list(pool.map(one,SEEDS))
        valid=[r for r in coarse if not r['failed'] and r['converged']]
        if not valid:
            dump(folder/'result.json',dict(material=m,failed=True,error='No converged 16x16 endpoint in four registered seeds',coarse=coarse,total_attempt_seconds=sum(r['total_seconds'] for r in coarse),wall_seconds=time.monotonic()-start));return
        chosen=min(valid,key=lambda r:r['Omega']);dump(folder/'coarse-choice.json',dict(receipt=chosen,criterion='min converged Omega; development error unused'))
        fine=solve(pre,cfg,folder/'fine24',ref,chosen['output']);wall=time.monotonic()-start;reused=False
    dump(folder/'result.json',dict(material=m,failed=fine['failed'],coarse=coarse,coarse_selected=chosen,fine=fine,reused_existing_MoTe2=reused,
       total_attempt_seconds=sum(r['total_seconds'] for r in coarse)+fine['total_seconds'],total_mlwf_seconds=sum(r.get('mlwf_seconds',0) for r in coarse)+fine.get('mlwf_seconds',0),
       wall_seconds=wall,wall_estimated_from_existing_attempts=reused))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','pilot','gate','register-expansion','material']);p.add_argument('--output',required=True,type=Path);p.add_argument('--mesh',type=int);p.add_argument('--material');a=p.parse_args()
    if a.action=='register':register(a.output)
    elif a.action=='pilot':pilot(a.output,a.mesh)
    elif a.action=='gate':print('Gate:',gate(a.output))
    elif a.action=='register-expansion':register_expansion(a.output)
    else:material(a.output,a.material)
