"""Exactly one predetermined configuration and four fresh seeds per material."""
import sys, os, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE/'source'))
from workflow.prepare import prepare
from workflow.run import Server, sha, CONSTRAINTS
from workflow.configuration import active_config
from workflow.selection import load, dump, digest, metrics, choose_omega, SEEDS
from tools.evaluation import Model

def run(material):
    mesh=int(sys.argv[2]);assert mesh in [20,24]
    old=BASE.parent/'no-scan-dev-20261124'/material
    original=load(old/'run.json');out=BASE/material/str(mesh);out.mkdir(parents=True,exist_ok=False)
    pre=Path(original['inputs']);cfg=dict(load(old/'config.json'),kmesh=[mesh,mesh,1])
    assert cfg['num_wann']==13
    cached=np.load(old/'development-reference.npz');q=cached['k'];ref=cached['reference']
    info={key:original[key] for key in ['L','U','fermi_level','target_offset','target_count']}
    for name,h in original['input_sha256'].items():assert sha(pre/name)==h
    dump(out/'config.json',cfg);dump(out/'development-kpoints.json',q.tolist())
    np.savez_compressed(out/'development-reference.npz',reference=ref,k=q)
    dump(out/'run.json',dict(material=material,mesh=mesh,inputs=str(pre),input_sha256=original['input_sha256'],**info,seeds=SEEDS,development_only=True,fixed_16mesh_parameters=True,DFT_rerun=False))
    def solve(seed):
        folder=out/'seeds'/str(seed);folder.mkdir(parents=True,exist_ok=False)
        c=dict(cfg,mlwf_initial_global_seed=seed)
        dump(folder/'config.json',c)
        row=dict(material=material,seed=seed,failed=True,converged=False,output=str(folder),config_sha256=digest(c))
        start=time.monotonic();server=None
        try:
            server=Server(pre,out/'config.json',os.environ['AW_JULIA'],folder/'solver.log')
            answer=server.invoke(c,folder/'model')
            if not answer['success']: raise RuntimeError(answer['error'])
            r=answer['report']
            if not all(np.isfinite(r[k]) and 0<=r[k]<1e-8 for k in CONSTRAINTS):
                raise ValueError('Invalid endpoint constraints')
            if not np.isfinite(r['Omega']) or not np.isfinite(r['MLWF_projected_gradient_inf']):
                raise ValueError('Nonfinite Omega/gradient')
            pred=Model(folder/'model',mesh=mesh).bands(q)
            assert pred.shape==ref.shape
            row.update(failed=False,converged=r['MLWF_converged'],Omega=r['Omega'],
                 gradient=r['MLWF_projected_gradient_inf'],iterations=r['MLWF_iterations_actual'],
                 mlwf_seconds=r['MLWF_seconds'],stop=r['MLWF_stop_reason'],
                 constraints={k:r[k] for k in CONSTRAINTS},development=metrics(ref,pred,info['fermi_level']),
                 per_band_RMS_meV=np.sqrt(np.mean((1000*(pred-ref))**2,axis=0)).tolist(),
                 endpoint_sha256={n:sha(folder/'model'/n) for n in
                      ('H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json')})
            np.savez_compressed(folder/'development-prediction.npz',prediction=pred)
        except Exception as e:
            row['error']=str(e)
        finally:
            if server: server.close()
        row['total_seconds']=time.monotonic()-start
        dump(folder/'receipt.json',row)
        print(material,seed,row.get('error',row.get('development')),flush=True)
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(solve,SEEDS))
    index=choose_omega(rows)
    dump(out/'result.json',dict(development_only=True,screen_performed=False,selected_index=index,
         selected=None if index is None else rows[index],seeds=rows))
    if index is None: raise RuntimeError('All four seeds failed')

if __name__=='__main__': run(sys.argv[1])
