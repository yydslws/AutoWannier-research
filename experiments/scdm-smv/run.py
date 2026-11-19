"""Fixed-model comparison. No search/reselection, explicit shared per-attempt budget."""
import argparse,hashlib,json,os,subprocess,sys,time,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
BASE=Path(os.environ['AW_DATA'])/'scdm-smv-20261119-r2'
INPUT=Path(os.environ['AW_DATA'])/'scdm-entanglement/inputs'
MATERIALS={'ZrS2':(4,14),'MoTe2':(16,11)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def invoke(config,inputs,out):
    out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',config);t=time.monotonic()
    with (out/'solve.log').open('w') as log:
        try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'sparse_calc_scdm_frozen_band.jl'),
          '--config',str(out/'config.json'),'--deeph_dir',str(inputs),'--scdm_dir',str(out)],stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
        except subprocess.TimeoutExpired:rc=124
    r=dict(returncode=rc,seconds=time.monotonic()-t,output=str(out),failed=rc!=0,budget_seconds=600)
    dump(out/'receipt.json',r);return r

def run(material):
    inputs=INPUT/material;cfgdir=ROOT/'experiments/scdm-smv/configs'
    frozen=json.loads((cfgdir/(material+'.json')).read_text());out=BASE/'runs'/material;out.mkdir(parents=True,exist_ok=False)
    original=Path(os.environ['AW_DATA'])/'scdm-entanglement-v2/runs'/material
    for name,key in [('scdm-selection.json','source_selection_sha256'),('smv-results.json','source_smv_sha256')]:
        if sha(original/name)!=frozen[key]:raise ValueError('Prior selection changed')
    seed=Path(frozen['scdm']['erfc-lowdin-optimal']['output'])/'W_AO.h5'
    if sha(seed)!=frozen['seed_W_AO_sha256']:raise ValueError('Seed changed')
    input_receipt=json.loads((inputs/'input-receipt.json').read_text())
    for name,s in input_receipt['sha256'].items():
        if sha(inputs/name)!=s:raise ValueError('Input changed')
    records=[]
    for case in frozen['smv']:
        identifier=case['id'].split('-')[-1]
        cfg=dict(case['config'],calc_job='disentangle',window_search='default',window_parameters=case['window_parameters'],
                 window_search_defer_test=True,disentangle_seconds=40,use_MLWF=False,methods={'auto_window':True})
        configs={'A-smv':cfg}
        for arm,group in [('B-pao','erfc-pao-optimal'),('C-lowdin','erfc-lowdin-optimal')]:
            configs[arm]=dict(frozen['scdm'][group]['config'],calc_job='scdm_entanglement',use_MLWF=False)
        configs['D-seeded']=dict(cfg,methods={'auto_window':True,'scdm_seed_smv':True},
            scdm_seed_ao_path=str(seed),scdm_seed_ao_sha256=frozen['seed_W_AO_sha256'])
        for arm,c in configs.items():
            r=invoke(c,inputs,out/identifier/arm);r.update(arm=arm,case=identifier);records.append(r)
            if not r['failed']:
                report=json.loads((Path(r['output'])/'disentangle-report.json').read_text())
                if report.get('freeze_projector_error',0)>1e-8 or report.get('orthonormality_error',0)>1e-8:raise ValueError('Constraint/orthonormality failure')
                if arm=='D-seeded':
                    other=json.loads((out/identifier/'A-smv/disentangle-report.json').read_text())
                    for key in ('active_mask_sha256','frozen_mask_sha256'):
                        if report[key]!=other[key]:raise ValueError('Paired masks differ')
            dump(out/'progress.json',records)
    dump(out/'complete.json',dict(records=records,input_receipt=input_receipt))

def metrics(ref,pred,ef):
    if pred.shape!=ref.shape or not np.isfinite(pred).all():raise ValueError('Bad mapping/nonfinite bands')
    delta=1000*(pred-ref);near=abs(ref-ef)<=2
    def stats(x):return None if not x.size else dict(RMS_meV=float(np.sqrt(np.mean(x*x))),max_meV=float(np.max(abs(x))))
    return dict(all_target=stats(delta),Ef_pm2=stats(delta[near]),outside_Ef_pm2=stats(delta[~near]),per_band_RMS_meV=np.sqrt(np.mean(delta*delta,axis=0)).tolist())

def evaluate():
    marker=BASE/'evaluation-opened.json'
    if marker.exists():raise ValueError('Evaluation already opened')
    files={};cases={}
    for m in MATERIALS:
        p=BASE/'runs'/m/'complete.json';files[str(p)]=sha(p);cases[m]=json.loads(p.read_text())['records']
        if len(cases[m])!=12:raise ValueError('Incomplete cases')
        for r in cases[m]:
            if not r['failed']:
                for name in ('config.json','H_k_wann.h5','disentangle-report.json'):
                    p=Path(r['output'])/name;files[str(p)]=sha(p)
    dump(BASE/'model-freeze.json',dict(files=files,holdout_previously_opened=True))
    dump(marker,dict(model_manifest_sha256=sha(BASE/'model-freeze.json'),exploratory_reuse=True))
    pt=ROOT/'experiments/scdm-entanglement/configs'
    points={'development':np.array(json.loads((pt/'development-kpoints.json').read_text())),
            'holdout':np.array(json.loads((pt/'holdout-kpoints.json').read_text())),
            'training':np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))}
    result={}
    for m,rows in cases.items():
        ao=AO(INPUT/m);o,n=MATERIALS[m];references={k:ao.bands(q)[:,o:o+n] for k,q in points.items()};result[m]=[]
        for r in rows:
            if not r['failed']:
                model=Model(r['output'],mesh=12)
                r['metrics']={k:metrics(references[k],model.bands(q),ao.ef) for k,q in points.items()}
                r['diagnostics']=json.loads((Path(r['output'])/'disentangle-report.json').read_text())
                if r['metrics']['development']['all_target']['RMS_meV']>10000:
                    dump(BASE/'abnormal-result.json',r);raise ValueError('Gross development error')
            result[m].append(r);dump(BASE/'results.json',result)
    print(json.dumps({m:[dict(arm=r['arm'],case=r['case'],failed=r['failed'],holdout=r.get('metrics',{}).get('holdout')) for r in rows] for m,rows in result.items()},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=[*MATERIALS,'evaluate']);a=p.parse_args()
    evaluate() if a.phase=='evaluate' else run(a.phase)
