import json, re, sys, time, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tools.evaluation import AO,Model
from tools.external_baselines import eta2,energy_zero
from workflow.prepare import resolve_target,training
from workflow.selection import metrics
from workflow.run import run
root=Path(__file__).resolve().parent
m,method=sys.argv[1:]
d=root/m
def load(p): return json.loads(p.read_text())
def save(p,obj): p.write_text(json.dumps(obj,indent=2,default=lambda x:x.item()))
reg=load(d/'settings.json')
source=Path(reg['source'])
from verify_scf import verify
verify(source/'raw')
pre=source/'preprocessed'
cfg=load(d/'config.json')
mesh=cfg['kmesh']; coarse=cfg['coarse_kmesh']
out=d/method
dev=np.asarray(load(d/'dev.json'))
start=time.monotonic()
if method=='ours':
    rc=run(SimpleNamespace(config=str(d/'config.json'),deeph_dir=str(pre),scdm_dir=str(out),development_kpoints=str(d/'dev.json'),julia=None,workers=1,capacity_policy='single_stage'))
    if rc: sys.exit(rc)
    info=load(out/'run.json')
    o,n=info['target_offset'],info['target_count']
    selected=load(out/'result.json')['selected']
    models={key:Path(selected[key]['receipt']['output']) for key in ('all_target','equal_wf')}
else:
    out.mkdir()
    ao=AO(pre)
    en,w=training(ao,mesh)
    o,n=resolve_target(cfg,en,w,np.loadtxt(pre/'element.dat',dtype=int,ndmin=1),ao.types,float(ao.ef),spinful=False)
    del ao,en,w
    entry=dict(inputs=str(pre),target_offset=o,target_count=n,kmesh=mesh,projection_orbitals=cfg['target']['orbitals'],dev_kpoints=str(d/'dev.json'))
    save(out/'registry.json',{'materials':{m:entry}})
    subprocess.run([sys.executable,str(root/'code/tools/external_baselines.py'),m,'--methods',method,'--registry',str(out/'registry.json'),'--output',str(out),'--workers','1'],check=True)
    choice=load(out/m/'result.json')['methods'][method]['selected']
    if not choice: sys.exit('No valid baseline endpoint')
    models={method:out/m/choice}
elapsed=time.monotonic()-start
ao=AO(pre)
q=np.array(load(d/'holdout.json'))
def bands(obj): return np.concatenate([obj.bands(chunk) for chunk in np.array_split(q,125)])
full=bands(ao); ef=ao.ef; e0=energy_zero(full,ef)[0]
ref=full[:,o:o+n]
scores={}
for key,path in models.items():
    model=Model(path/'model',mesh=mesh)
    pred=bands(model)[:,:n]
    bins=[]
    for low in np.arange(-3,5,.5):
        mask=(ref>=ef+low)&(ref<ef+low+.5)
        bins.append(dict(low_eV=low,count=int(mask.sum()),RMS_meV=float(np.sqrt(np.mean((pred[mask]-ref[mask])**2))*1000) if mask.any() else None))
    scores[key]=dict(metrics=metrics(ref,pred,ef),eta2_meV=eta2(ref,pred,e0)[0],energy_bins=bins,num_wann=load(path/'config.json')['num_wann'],single_run=load(path/'receipt.json'),stages=load(path/'model/disentangle-report.json').get('convergence_stages'),model=str(path))
save(out/'holdout-score.json',dict(scores=scores,workflow_seconds=elapsed,mesh=mesh,coarse_mesh=coarse))
