"""Freeze all five material decisions/repeats before opening the new held-out set."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
BASE=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
TARGETS={'ZrS2':(4,14),'MoTe2':(16,11),'GaS':(12,16),'MoS2':(6,11),'SnSe2':(5,12)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if (BASE/'holdout-opened.json').exists():raise ValueError('Holdout already opened; no repeat tuning/evaluation')
models={};files={}
for m in TARGETS:
    models[m]=[]
    for arm in ('direct','frozen','frozen-reselect'):
        d=BASE/'runs'/m/arm
        if json.loads((d/'receipt.json').read_text())['returncode']!=0:raise ValueError('Unresolved fixed arm: '+m+'/'+arm)
        models[m].append((arm,d))
    progress=json.loads((BASE/'mlwf'/m/'progress.json').read_text())
    if [r['seed'] for r in progress]!=list(range(2026111941,2026111941+len(progress))):raise ValueError('Wrong MLWF seeds')
    stopped=BASE/'mlwf'/m/'stopped.json'
    if len(progress)!=3 and not stopped.exists():raise ValueError('MLWF repetitions not complete: '+m)
    for row in progress:
        if row.get('failed'):raise ValueError('Unresolved MLWF engineering failure: '+m)
        models[m].append((f"frozen-MLWF-{row['seed']}",BASE/'mlwf'/m/str(row['seed'])))
    for arm,d in models[m]:
        for name in ('config.json','receipt.json','H_k_wann.h5','W_AO.h5','U_optimized.h5','disentangle-report.json'):
            files[str(d/name)]=sha(d/name)
        r=json.loads((d/'disentangle-report.json').read_text())
        if r['orthonormality_error']>1e-8 or r.get('final_frozen_projector_error',0)>1e-8:raise ValueError('Invalid constraints')
    for name in ('progress.json','stopped.json'):
        p=BASE/'mlwf'/m/name
        if p.exists():files[str(p)]=sha(p)
    p=BASE/'receipts'/f'{m}.json';files[str(p)]=sha(p)
    if m not in ('ZrS2','MoTe2'):
        for name in ('registered-grid.json','winner.json'):
            p=BASE/'selection'/m/name;files[str(p)]=sha(p)
pointsfile=ROOT/'experiments/frozen-scdm-extension/configs/holdout-kpoints.json'
files[str(pointsfile)]=sha(pointsfile)
dump(BASE/'model-freeze.json',dict(files=files,materials=list(TARGETS)))
dump(BASE/'holdout-opened.json',dict(model_freeze_sha256=sha(BASE/'model-freeze.json'),points_sha256=sha(pointsfile)))
q=np.array(json.loads(pointsfile.read_text()));results={}
for m,(o,n) in TARGETS.items():
    receipt=json.loads((BASE/'receipts'/f'{m}.json').read_text());pre=Path(receipt['path'])
    for name,h in receipt['sha256'].items():
        if sha(pre/name)!=h:raise ValueError('Inputs changed')
    ao=AO(pre);ref=ao.bands(q)[:,o:o+n];results[m]=[]
    for arm,d in models[m]:
        row=dict(arm=arm,output=str(d),metrics=metrics(ref,Model(d).bands(q),ao.ef))
        results[m].append(row);dump(BASE/'holdout-results.json',results)
    print(m,[(r['arm'],r['metrics']['all_target']['RMS_meV'],r['metrics']['Ef_pm2']['RMS_meV']) for r in results[m]])
