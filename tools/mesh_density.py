"""Registered single-seed mesh comparison; reads development coordinates only."""
import argparse
import copy
import os
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workflow.run import Server, sha, CONSTRAINTS
from workflow.selection import load, dump, metrics, digest
from tools.evaluation import AO, Model

SEED = 2026112211
MAIN = ['GaS','GaSe','GaTe','InSe','hBN','InS','GaN','BP','AlN','InTe']


def boundary(model):
    # Split Nyquist images are combined in squared-norm mass with multiplicity,
    # making the result equal to the unique discrete Fourier coefficients.
    r, h = model.r, model.h
    multiplicity = 2. ** (abs(r[:,:2]) == 8).sum(axis=1)
    w = np.sum(abs(h)**2, axis=(1,2))*multiplicity
    shell = np.max(abs(r[:,:2]), axis=1)
    off = shell > 0
    return {f'outer{width}_{denom}_fraction':float(w[shell >= 9-width].sum()/w[mask].sum())
            for width in (1,2) for denom,mask in [('all',np.ones(len(w),bool)),('offsite',off)]}


def register(data, out):
    old = data/'no-scan-dev-20261124'
    rows = {}
    for material in load(old/'protocol.json')['materials']:
        meta = load(old/material/'run.json')
        cfg = load(old/material/'config.json')
        scan = data/'final-validation-20261123/complete'/f'{material}.json'
        rows[material] = dict(inputs=meta['inputs'], input_sha256=meta['input_sha256'],
             config=cfg, target_offset=meta['target_offset'], target_count=meta['target_count'],
             development_points=load(old/material/'development-kpoints.json'),scan_result=str(scan))
    for batch, names in [('six',['WS2','PtS2','ZrTe2','NbSe2','InS','GaN']),('five',['BP','AlN','InTe','TiS2'])]:
        base = data/f'projectability-prospective-{batch}-20261124'
        for material in names:
            arm = base/'runs'/material/'none'
            meta = load(arm/'run.json')
            result = load(arm/'result.json')
            receipt = result['selected']['all_target']['receipt']
            cfg = load(Path(receipt['output'])/'config.json')
            # The endpoint path also covers confirmations shared from scan.
            scanmeta = load(base/'runs'/material/'scan/run.json')
            rows[material] = dict(inputs=scanmeta['inputs'],input_sha256=meta['input_sha256'],
                 config=cfg,target_offset=meta['target_offset'],target_count=meta['target_count'],
                 development_points=load(base/'points/development224.json'),
                 scan_result=str(base/'runs'/material/'scan/result.json'))
    for material, row in rows.items():
        row['config'].pop('mlwf_initial_global_seed',None)
        assert row['config']['num_wann']==row['target_count']
        if material in MAIN:
            selected = load(row['scan_result'])['selected']['all_target']
            receipt = selected['receipt']
            scfg = load(Path(receipt['output'])/'config.json')
            assert (scfg['common_target_offset'],scfg['common_target_count'])==(row['target_offset'],row['target_count'])
            row['scan'] = dict(receipt=receipt,config=scfg,candidate=selected['candidate_id'])
    assert len(rows)==26
    dump(out/'registration.json',dict(development_only=True,seed=SEED,meshes=[16,20,24],
        mlwf_seconds=3600, fixed_training_metadata='16x16 no-scan configuration; only kmesh changes',
        significant='target RMS reduction >=30% and >=0.5 meV from 16 to 24',
        proxy='outer 1/2 layers in max(abs(R1),abs(R2)); squared Frobenius mass; Nyquist multiplicity corrected; all and offsite denominators',
        materials=rows))


def run(out, material, mesh):
    row=load(out/'registration.json')['materials'][material]
    folder=out/material/str(mesh);folder.mkdir(parents=True,exist_ok=False)
    pre=Path(row['inputs'])
    for name, expected in row['input_sha256'].items():
        assert sha(pre/name)==expected, (material,name)
    cfg=dict(copy.deepcopy(row['config']),kmesh=[mesh,mesh,1],mlwf_initial_global_seed=SEED,mlwf_seconds=3600.)
    dump(folder/'config.json',cfg)
    receipt=dict(material=material,mesh=mesh,seed=SEED,failed=True,config_sha256=digest(cfg))
    server=None;start=time.monotonic()
    try:
        server=Server(pre,folder/'config.json',os.environ['AW_JULIA'],folder/'solver.log')
        ready=time.monotonic()
        answer=server.invoke(cfg,folder/'model')
        if not answer['success']:raise RuntimeError(answer['error'])
        r=answer['report'];dump(folder/'report.json',r)
        assert all(np.isfinite(r[k]) and 0<=r[k]<1e-8 for k in CONSTRAINTS)
        assert np.isfinite(r['Omega']) and np.isfinite(r['MLWF_projected_gradient_inf'])
        training_done=time.monotonic()
        # Freeze the reference-free proxy before loading development references.
        model=Model(folder/'model',mesh=mesh)
        if mesh==16:
            proxy=boundary(model);dump(folder/'boundary.json',proxy)
        q=np.array(row['development_points']);ao=AO(pre)
        o,n=row['target_offset'],row['target_count']
        ref=ao.bands(q)[:,o:o+n];pred=model.bands(q)[:,:n]
        np.savez_compressed(folder/'development.npz',reference=ref,prediction=pred,k=q)
        receipt.update(failed=False,development=metrics(ref,pred,ao.ef),Omega=r['Omega'],
            converged=r['MLWF_converged'],gradient=r['MLWF_projected_gradient_inf'],
            mlwf_seconds=r['MLWF_seconds'],solver_seconds=answer['seconds'],
            setup_seconds=ready-start,training_seconds=training_done-start,
            endpoint_sha256={name:sha(folder/'model'/name) for name in ['H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json']})
    except Exception as exc:
        receipt['error']=str(exc)
    finally:
        if server:server.close()
    receipt['total_seconds']=time.monotonic()-start
    dump(folder/'receipt.json',receipt)
    print(receipt,flush=True)
    if receipt['failed']:raise RuntimeError(receipt['error'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--data',type=Path)
    p.add_argument('--material');p.add_argument('--mesh',type=int,choices=[16,20,24]);a=p.parse_args()
    if a.action=='register':register(a.data,a.output)
    else:run(a.output,a.material,a.mesh)
