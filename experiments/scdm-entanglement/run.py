"""Finite SCDM/SMV comparison; held-out points are only read in the final phase."""
import argparse, hashlib, itertools, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
BASE=Path(os.environ['AW_DATA'])/'scdm-entanglement'
MATERIALS={'ZrS2':(4,14),'MoTe2':(16,11)}
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def solve(cmd,log,seconds):
    with Path(log).open('w') as f:
        try:return subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=seconds).returncode
        except subprocess.TimeoutExpired:return 124

def metrics(reference,prediction,ef):
    if reference.shape!=prediction.shape or not np.isfinite(prediction).all():raise ValueError('Invalid target mapping or nonfinite prediction')
    delta=1000*(prediction-reference);mask=abs(reference-ef)<=2
    def stats(x):return dict(RMS_meV=float(np.sqrt(np.mean(x*x))),max_meV=float(np.max(abs(x))))
    return dict(all_target=stats(delta),Ef_pm2=stats(delta[mask]),per_band_RMS_meV=np.sqrt(np.mean(delta*delta,axis=0)).tolist())
def common_config(material):
    c=json.loads((ROOT/'experiments/window-search/configs'/f'{material}-auto.json').read_text())
    offset,nw=MATERIALS[material]
    c.update(use_MLWF=False,window_search_defer_test=True,disentangle_seconds=40,
             mlwf_f_tol=0,common_target_offset=offset,common_target_count=nw)
    return c

def material_run(material):
    out=BASE/'runs'/material;out.mkdir(parents=True,exist_ok=False)
    inputs=BASE/'inputs'/material;c=common_config(material);offset,nw=MATERIALS[material]
    input_receipt=json.loads((inputs/'input-receipt.json').read_text())
    for name,sha in input_receipt['sha256'].items():
        if digest(inputs/name)!=sha:raise ValueError('Input changed '+name)
    manifest=[]
    for kernel,basis,anchor,mu,sigma in itertools.product(('erfc','gaussian'),('pao','lowdin'),('optimal','gamma'),(0,2,4),(1,3)):
        cfg=dict(c,calc_job='scdm_entanglement',methods={'scdm_entanglement':True},
            scdm_entanglement=kernel,scdm_basis=basis,scdm_anchor=anchor,
            scdm_mu=c['fermi_level']+mu,scdm_sigma=sigma,scdm_exclude_bands=offset)
        manifest.append(dict(id=f'{kernel}-{basis}-{anchor}-mu{mu}-s{sigma}',config=cfg))
    dump(out/'manifest.json',manifest)
    cmd=[os.environ['AW_JULIA'],'--project='+str(ROOT)]
    rc=solve(cmd+[str(ROOT/'experiments/scdm-entanglement/sweep.jl'),str(inputs),str(out/'manifest.json'),str(out/'scdm')],out/'sweep.log',3600)
    if rc:raise RuntimeError('SCDM sweep failed '+str(rc))
    dev=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()))
    train=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
    ao=AO(inputs);ref=ao.bands(dev)[:,offset:offset+nw];trainref=ao.bands(train)[:,offset:offset+nw]
    records=[];winners={}
    receipts=json.loads((out/'scdm/sweep-receipt.json').read_text())
    for item,receipt in zip(manifest,receipts['candidates']):
        row=dict(id=item['id'],config=item['config'],failed=not receipt['success'],seconds=receipt['seconds'])
        directory=out/'scdm'/item['id']
        if not row['failed']:
            report=json.loads((directory/'disentangle-report.json').read_text())
            if report['orthonormality_error']>1e-8:raise ValueError('SCDM orthonormality failure')
            model=Model(directory,mesh=12)
            row.update(development=metrics(ref,model.bands(dev),ao.ef),training=metrics(trainref,model.bands(train),ao.ef),diagnostics=report,output=str(directory))
            group='-'.join(item['id'].split('-')[:3])
            if group not in winners or row['development']['all_target']['RMS_meV']<winners[group]['development']['all_target']['RMS_meV']:winners[group]=row
        else:row['reason']=receipt.get('error')
        records.append(row)
    # Preserve the fixed registered grid even when a group has no successful model.
    for kernel,basis,anchor in itertools.product(('erfc','gaussian'),('pao','lowdin'),('optimal','gamma')):
        winners.setdefault(f'{kernel}-{basis}-{anchor}',None)
    if any(w and (w['development']['all_target']['RMS_meV']>10000 or w['development']['all_target']['max_meV']>100000) for w in winners.values()):
        dump(out/'abnormal-development.json',dict(records=records,winners=winners));raise ValueError('Gross development error: stop before holdout')
    dump(out/'scdm-selection.json',dict(records=records,winners=winners,selection_split='development',holdout_opened=False,input_receipt=input_receipt,shared_seconds=receipts['shared_seconds']))
    baseline=[]
    for label,seed in [('default',2026111901)]+[('random6',s) for s in (2026111901,2026111902,2026111903)]:
        cfg=dict(c,methods={'auto_window':True},window_search='default' if label=='default' else 'random',window_search_seed=seed,window_search_evaluations=6)
        dest=out/f'smv-{label}-{seed}';dest.mkdir();dump(dest/'config.json',cfg)
        rc=solve(cmd+[str(ROOT/'sparse_calc_scdm_frozen_band.jl'),'--config',str(dest/'config.json'),'--deeph_dir',str(inputs),'--scdm_dir',str(dest)],dest/'solve.log',1200)
        row=dict(id=dest.name,failed=rc!=0,returncode=rc,output=str(dest),config=cfg)
        if not row['failed']:
            model=Model(dest,mesh=12);row.update(development=metrics(ref,model.bands(dev),ao.ef),training=metrics(trainref,model.bands(train),ao.ef),diagnostics=json.loads((dest/'disentangle-report.json').read_text()))
        baseline.append(row);dump(out/'smv-results.json',baseline)
    print(material,'SCDM selections frozen; SMV completed',flush=True)

def evaluate():
    # Freeze every development choice before reading the new held-out points.
    freeze=BASE/'comparison-freeze.json';opened=BASE/'holdout-opened.json'
    if freeze.exists() or opened.exists():raise ValueError('Refuse repeat finalization without audit')
    frozen={};selections={}
    for m in MATERIALS:
        out=BASE/'runs'/m
        for name in ('scdm-selection.json','smv-results.json'):
            p=out/name;frozen[str(p)]=digest(p)
        s=json.loads((out/'scdm-selection.json').read_text());rows=[r for r in s['winners'].values() if r is not None]+json.loads((out/'smv-results.json').read_text())
        selections[m]=rows
        for row in rows:
            if row['failed']:continue
            for name in ('config.json','H_k_wann.h5','disentangle-report.json'):
                p=Path(row['output'])/name;frozen[str(p)]=digest(p)
    dump(freeze,dict(files=frozen,holdout_opened=False))
    pointsfile=ROOT/'experiments/scdm-entanglement/configs/holdout-kpoints.json'
    dump(opened,dict(freeze_sha256=digest(freeze),points_sha256=digest(pointsfile)))
    points=np.array(json.loads(pointsfile.read_text()));result={}
    for material,rows in selections.items():
        inputs=BASE/'inputs'/material;offset,nw=MATERIALS[material];ao=AO(inputs);ref=ao.bands(points)[:,offset:offset+nw]
        result[material]=[]
        for row in rows:
            if not row['failed']:row['holdout']=metrics(ref,Model(row['output'],mesh=12).bands(points),ao.ef)
            result[material].append(row)
            dump(BASE/'comparison-results.json',result)
    print(json.dumps({m:[dict(id=r['id'],holdout=r.get('holdout')) for r in rs] for m,rs in result.items()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['ZrS2','MoTe2','evaluate']);a=p.parse_args()
    evaluate() if a.phase=='evaluate' else material_run(a.phase)
