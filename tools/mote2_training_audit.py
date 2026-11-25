"""MoTe2 training-spectrum and SCDM singular-value diagnostics; development only."""
import argparse
import copy
import csv
from pathlib import Path
import sys
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.evaluation import AO,Model,read_complex
from workflow.selection import load,dump,metrics,SEEDS
from workflow.run import sha


def selected(path,kind='standard'):
    result=load(path)
    return result['selected'] if kind=='none' else result['selected']['all_target']['receipt']


def register(data,out):
    out.mkdir(parents=True,exist_ok=False)
    original=load(data/'mote2-final24-dev-diagnosis-20261125/registration.json')
    old=selected(data/'no-scan-dev-20261124/MoTe2/result.json','none')
    historical=selected(data/'final-validation-20261123/complete/MoTe2.json')
    new=next(r for r in original['original'] if r['seed']==original['original_selected_seed'])
    models=dict(same_target16=old,historical16=historical,final24=new)
    registry=dict(development_only=True,inputs=original['inputs'],input_sha256=original['input_sha256'],models=models)
    diagnostics={};singular=[];trainrows=[];bandrows=[]
    for name,r in models.items():
        p=Path(r['output']);cfg=load(p/'config.json');report=load(p/'model/disentangle-report.json');sc=report['scdm'];mesh=cfg['kmesh'][0]
        for filename,expected in r['endpoint_sha256'].items():assert sha(p/'model'/filename)==expected
        q=np.array([[i/mesh,j/mesh,0.] for i in range(mesh) for j in range(mesh)])
        ao=AO(original['inputs']);o,n=cfg['common_target_offset'],cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n]
        with h5py.File(p/'model/H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
        pred=np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2)[:,:n]
        interpolated=Model(p/'model',mesh=mesh).bands(q)[:,:n]
        assert np.max(abs(pred-interpolated))<1e-9
        met=metrics(ref,pred,ao.ef)
        trainrows.append(dict(model=name,mesh=mesh,target_offset=o,target_count=n,seed=r['seed'],Omega=r['Omega'],
            target_RMS_meV=met['all_target']['RMS_meV'],target_max_meV=met['all_target']['max_meV'],
            Ef_pm2_RMS_meV=None if met['Ef_pm2'] is None else met['Ef_pm2']['RMS_meV'],interpolation_max_difference_eV=float(np.max(abs(pred-interpolated)))))
        for j in range(n):bandrows.append(dict(model=name,target_band=j+1,PAO_band=o+j+1,RMS_meV=float(np.sqrt(np.mean((1000*(pred[:,j]-ref[:,j]))**2))),max_meV=float(np.max(abs(1000*(pred[:,j]-ref[:,j]))))))
        np.savez_compressed(out/f'{name}-training.npz',k=q,reference=ref,prediction=pred)
        frozen=sc['frozen'];fallback=[i+1 for i,a in enumerate(frozen) if a.get('alignment_unitary_completion_used',False)]
        for i,(gram,a) in enumerate(zip(sc['gram_eigenvalues'],frozen)):
            singular.append(dict(model=name,k_index=i+1,k1=q[i,0],k2=q[i,1],k3=0.,
                projection_min_singular=float(np.sqrt(max(0,min(gram)))),alignment_min_singular=a['gauge_min_singular'],
                alignment_rank=a.get('alignment_rank'),fallback=a.get('alignment_unitary_completion_used',False)))
        diagnostics[name]=dict(config=cfg,selected=sc['selected'],anchor=sc['anchor_point'],fallback_indices=fallback,
            fallback_count=len(fallback),training=met,
            smallest_projection=sorted([r for r in singular if r['model']==name],key=lambda r:r['projection_min_singular'])[:10],
            smallest_alignment=sorted([r for r in singular if r['model']==name],key=lambda r:r['alignment_min_singular'])[:10])
    fixed=copy.deepcopy(diagnostics['final24']['config']);oldsc=diagnostics['same_target16'];anchor=np.array(oldsc['anchor'])
    scaled=anchor*np.array(fixed['kmesh']);assert np.allclose(scaled,np.round(scaled))
    i,j,k=np.round(scaled).astype(int);assert k==0
    fixed.update(scdm_fixed_anchor_index=int(i*24+j+1),scdm_fixed_columns=oldsc['selected']['columns'],mlwf_seconds=3600.)
    fixed.pop('mlwf_initial_global_seed',None)
    registry.update(fixed_config=fixed,diagnostics=diagnostics)
    dump(out/'registration.json',registry)
    # Reuse original material-only development cache, never a holdout artifact.
    cache=np.load(data/'mote2-final24-dev-diagnosis-20261125/development-reference.npz')
    np.savez_compressed(out/'development-reference.npz',k=cache['k'],reference=cache['reference'])
    from workflow.selection import choose_omega
    # Adapter for the existing finite-budget development runner.
    dump(out/'runner-registration.json',dict(inputs=original['inputs'],input_sha256=original['input_sha256'],config=fixed,original=[new],original_selected_seed=new['seed']))
    for name,rows in [('training-errors.csv',trainrows),('training-per-band.csv',bandrows),('singular-values.csv',singular)]:
        with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(trainrows,flush=True)
    print({name:{k:v[k] for k in ['anchor','fallback_count']} for name,v in diagnostics.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();register(a.data,a.output)
