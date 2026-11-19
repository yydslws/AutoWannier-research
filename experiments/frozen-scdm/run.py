"""Two fixed SCDM models, one new held-out set; no tuning or iterative solver."""
import argparse,hashlib,itertools,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
BASE=Path(os.environ['AW_DATA'])/'frozen-scdm-20261119'
INPUT=Path(os.environ['AW_DATA'])/'scdm-entanglement/inputs'
MATERIALS={'ZrS2':(4,14),'MoTe2':(16,11)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(material):
    out=BASE/'runs'/material;out.mkdir(parents=True,exist_ok=False);inputs=INPUT/material
    receipt=json.loads((inputs/'input-receipt.json').read_text())
    for n,s in receipt['sha256'].items():
        if sha(inputs/n)!=s:raise ValueError('Input changed')
    original=json.loads((ROOT/'experiments/frozen-scdm/configs'/f'{material}.json').read_text());rows=[]
    for frozen in (False,True):
        arm='frozen' if frozen else 'direct';d=out/arm;d.mkdir()
        cfg=dict(original,scdm_frozen=frozen,scdm_frozen_halfwidth=2.,use_MLWF=False,calc_job='scdm_entanglement')
        dump(d/'config.json',cfg);start=time.monotonic()
        with (d/'solve.log').open('w') as log:
            try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'sparse_calc_scdm_frozen_band.jl'),
                '--config',str(d/'config.json'),'--deeph_dir',str(inputs),'--scdm_dir',str(d)],stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
            except subprocess.TimeoutExpired:rc=124
        row=dict(arm=arm,output=str(d),returncode=rc,seconds=time.monotonic()-start,failed=rc!=0)
        rows.append(row);dump(out/'progress.json',rows)
        if rc:raise RuntimeError('Material stopped: '+arm+' failed; preserve log and do not open holdout')
        r=json.loads((d/'disentangle-report.json').read_text())
        if r['orthonormality_error']>1e-8:raise ValueError('Bad orthogonality')
        if frozen and any(x['freeze_projector_error']>1e-8 for x in r['scdm']['frozen']):raise ValueError('Bad frozen projector')
    dump(out/'complete.json',dict(rows=rows,input_receipt=receipt))

def metrics(ref,pred,ef):
    if ref.shape!=pred.shape or not np.isfinite(pred).all():raise ValueError('Invalid model')
    delta=1000*(pred-ref);mask=abs(ref-ef)<=2
    def stats(v):return None if not v.size else dict(RMS_meV=float(np.sqrt(np.mean(v*v))),max_meV=float(np.max(abs(v))))
    return dict(all_target=stats(delta),Ef_pm2=stats(delta[mask]),outside_Ef_pm2=stats(delta[~mask]),per_band_RMS_meV=np.sqrt(np.mean(delta*delta,axis=0)).tolist())
def evaluate():
    if (BASE/'holdout-opened.json').exists():raise ValueError('No repeated holdout opening')
    files={};cases={}
    for m in MATERIALS:
        p=BASE/'runs'/m/'complete.json';files[str(p)]=sha(p);cases[m]=json.loads(p.read_text())['rows']
        if len(cases[m])!=2:raise ValueError('Incomplete comparison')
        for r in cases[m]:
            for name in ('config.json','H_k_wann.h5','disentangle-report.json'):
                p=Path(r['output'])/name;files[str(p)]=sha(p)
    for p in (ROOT/'experiments/frozen-scdm').glob('configs/*.json'):files[str(p)]=sha(p)
    dump(BASE/'model-freeze.json',dict(files=files))
    pointsfile=ROOT/'experiments/frozen-scdm/configs/holdout-kpoints.json'
    dump(BASE/'holdout-opened.json',dict(model_freeze_sha256=sha(BASE/'model-freeze.json'),point_sha256=sha(pointsfile)))
    points={'holdout':np.array(json.loads(pointsfile.read_text())),
        'development':np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text())),
        'training':np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))}
    results={}
    for m,rows in cases.items():
        o,n=MATERIALS[m];ao=AO(INPUT/m);references={k:ao.bands(q)[:,o:o+n] for k,q in points.items()};results[m]=[]
        for r in rows:
            model=Model(r['output'],mesh=12);r['metrics']={k:metrics(references[k],model.bands(q),ao.ef) for k,q in points.items()}
            r['diagnostics']=json.loads((Path(r['output'])/'disentangle-report.json').read_text());results[m].append(r)
            dump(BASE/'results.json',results)
    print(json.dumps({m:[dict(arm=r['arm'],metrics=r['metrics']) for r in rows] for m,rows in results.items()},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=[*MATERIALS,'evaluate']);a=p.parse_args()
    evaluate() if a.phase=='evaluate' else run(a.phase)
