"""Paired single-factor experiments. No holdout paths or scoring entry points."""
import argparse
import copy
import os
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workflow.run import Server, CONSTRAINTS, sha
from workflow.selection import load, dump, digest, metrics, capacity, candidates
from workflow.prepare import training, TRAIN
from workflow.targets import resolve_target
from workflow.configuration import preset
from tools.evaluation import AO, Model

SEED = 2026112211
SECONDS = 3600.


def run(material, base, output, workers):
    meta = load(base/'registration.json')['materials'][material]
    choice = load(base/'choices'/f'{material}.json')['choices']['all_target']
    pre = Path(meta['inputs'])
    for name, expected in meta['input_sha256'].items():
        if sha(pre/name) != expected:
            raise ValueError(f'Input changed: {material}/{name}')
    original = copy.deepcopy(meta['candidates'][choice]['config'])
    original.update(mlwf_seconds=SECONDS, mlwf_initial_global_seed=SEED)
    ao = AO(pre); energies, weights = training(ao)
    offset, count = meta['target_offset'], meta['target_count']
    qpath = ROOT/'experiments/final-validation/configs'/('development-new224.json' if meta['new_material'] else 'development-old224.json')
    q = np.asarray(load(qpath)); full_reference = ao.bands(q)
    out = output/material; out.mkdir(parents=True, exist_ok=False)
    dump(out/'solver-config.json', original)
    dump(out/'protocol.json', dict(development_only=True, material=material, baseline_candidate=meta['candidates'][choice]['id'],
         baseline_config=original, seed=SEED, seconds=SECONDS, development_sha256=sha(qpath), input_sha256=meta['input_sha256']))
    local = threading.local(); servers = []; lock = threading.Lock(); cache = {}

    def solve(config, label, target=(offset,count)):
        cfg = copy.deepcopy(config)
        cfg.update(mlwf_seconds=SECONDS, mlwf_initial_global_seed=SEED)
        if label == 'template': cfg.pop('mlwf_initial_global_seed')
        key = digest(dict(config=cfg,target=target))
        # Calls with equal effective configurations are reused only in sequential sweeps.
        if key in cache:
            return dict(cache[key], label=label, reused_from=cache[key]['label'])
        folder=out/label; folder.mkdir()
        dump(folder/'config.json',cfg)
        row=dict(label=label, config_sha256=digest(cfg), failed=True, output=str(folder),
                 target_offset=target[0],target_count=target[1],extra=cfg['num_wann']-target[1])
        start=time.monotonic()
        try:
            if not hasattr(local,'by_offset'): local.by_offset={}
            manifold=cfg['scdm_exclude_bands']
            if manifold not in local.by_offset:
                local.server=Server(pre,folder/'config.json',os.environ['AW_JULIA'],out/f'solver-{threading.get_ident()}-{manifold}.log')
                local.by_offset[manifold]=local.server
                with lock: servers.append(local.server)
            local.server=local.by_offset[manifold]
            answer=local.server.invoke(cfg,folder/'model')
            if not answer['success']: raise RuntimeError(answer['error'])
            report=answer['report']
            if not all(np.isfinite(report[k]) and 0<=report[k]<1e-8 for k in CONSTRAINTS):
                raise ValueError('Endpoint constraint failure')
            if not np.isfinite(report['Omega']) or not np.isfinite(report['MLWF_projected_gradient_inf']):
                raise ValueError('Nonfinite objective or gradient')
            o,n=target
            predicted=Model(folder/'model',mesh=16).bands(q)[:,:n]
            row.update(failed=False,development=metrics(full_reference[:,o:o+n],predicted,ao.ef),
                       Omega=report['Omega'],converged=report['MLWF_converged'],
                       gradient=report['MLWF_projected_gradient_inf'],mlwf_seconds=report['MLWF_seconds'],
                       stop=report['MLWF_stop_reason'],constraints={k:report[k] for k in CONSTRAINTS})
        except Exception as exc:
            row['error']=str(exc)
            server=getattr(local,'server',None)
            if server and (isinstance(exc,TimeoutError) or server.p.poll() is not None):
                server.close();local.by_offset.pop(cfg['scdm_exclude_bands'],None);local.server=None
        row['total_seconds']=time.monotonic()-start
        dump(folder/'receipt.json',row); cache[key]=row
        print(material,label,row.get('development',row.get('error')),flush=True)
        return row

    def changed(**kw):
        return dict(original,**kw)

    def error(row):
        return float('inf') if row['failed'] else row['development']['all_target']['RMS_meV']

    def capacity_config(extra):
        cfg=changed(num_wann=count+extra)
        # Capacity-dependent upper bound is the same derived rule as the registered six-value scan.
        upper,_,failure=capacity(energies,meta['L']-.1,float(ao.ef),count+extra)
        if failure: raise ValueError(failure)
        cfg['scdm_frozen_bounds']=[meta['L']-.1-float(ao.ef),upper]
        return cfg

    try:
        tasks=[('baseline',original),('gap-0.1',changed(scdm_frozen_policy='target_gap',scdm_frozen_gap_delta=.1)),
               ('gap-0.3',changed(scdm_frozen_policy='target_gap',scdm_frozen_gap_delta=.3)),
               ('mu-target-top',changed(scdm_mu_policy='target_top')),('template',original)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(lambda t:solve(t[1],t[0]),tasks))
        dump(out/'paired.json',rows)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fixed=list(pool.map(lambda extra:solve(capacity_config(extra),f'fixed-extra{extra}'),(0,1,2,4,6,9)))
        adaptive=[]; best=float('inf'); stop='manifold_limit'
        limit=min(len(original['scdm_column_pool']),energies.shape[1]-offset)-count
        for extra in range(limit+1):
            row=solve(capacity_config(extra),f'adaptive-extra{extra}');adaptive.append(row)
            value=error(row)
            if value>=best:
                stop='first_failure' if row['failed'] else 'first_non_improvement'
                break
            best=value
        def summarize(rr):
            good=[r for r in rr if not r['failed']]
            winner=min(good,key=error) if good else None
            return dict(rows=rr,selected=winner,total_seconds=sum(r['total_seconds'] for r in rr))
        result=dict(development_only=True,paired=rows,fixed=summarize(fixed),adaptive=dict(summarize(adaptive),stop=stop))
        if material=='MoSe2':
            target_config={'target':{'orbitals':'Mo:d, Se:p'}}
            elements=np.loadtxt(pre/'element.dat',dtype=int,ndmin=1)
            o,n=resolve_target(target_config,energies,weights,elements,ao.types,float(ao.ef))
            if n!=11: raise ValueError('Mo d + Se p must resolve to 11 bands')
            lower,upper=float(energies[:,o:o+n].min()),float(energies[:,o:o+n].max())
            configs=load(ROOT/'experiments/final-validation/configs/MoSe2.json')
            cs=candidates(preset(configs,'reference'),preset(configs,'expanded'),energies,lower,upper,float(ao.ef),n,o)
            def reselect(item):
                i,c=item
                if c['error']:
                    return dict(label=c['id'],failed=True,error=c['error'],total_seconds=0.)
                return solve(c['config'],f'MoSe2-11-{i:02d}',(o,n))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                reselected=list(pool.map(reselect,enumerate(cs)))
            # Compare both target definitions on their shared 11-band interval.
            old=rows[0]
            if not old['failed']:
                result['MoSe2_baseline_on_11']=metrics(full_reference[:,o:o+n],Model(Path(old['output'])/'model',mesh=16).bands(q)[:,o-offset:o-offset+n],ao.ef)
            result['MoSe2_11']=dict(summarize(reselected),target_offset=o,target_count=n)
        dump(out/'result.json',result)
    finally:
        for server in servers:
            if not server.log.closed: server.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('material');p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=5)
    a=p.parse_args();run(a.material,a.base,a.output,a.workers)
