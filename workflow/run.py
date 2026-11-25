"""One-material runner with reusable AO preparation, fresh optimizations and receipts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import os
import select
import subprocess
import threading
import time
import numpy as np
from tools.evaluation import Model
from .selection import (SEARCH_SEED, SEEDS, METRICS, dump, load, digest,
                        metrics, choose_error, choose_omega)
from .prepare import prepare

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ('orthonormality_error', 'final_frozen_projector_error', 'subspace_change_after_MLWF')


class Server:
    """Reuse AO geometry while constructing every trial from a fresh SCDM gauge."""
    def __init__(self, pre, config, julia, log):
        self.log = Path(log).open('w')
        self.p = subprocess.Popen([julia, '--project='+str(ROOT), str(ROOT/'workflow/solver.jl'),
                                  str(pre),str(config)], stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  stderr=self.log,text=True,bufsize=1)
        try:
            if not self.receive(1800)['ready']:
                raise RuntimeError('Solver not ready')
        except BaseException:
            self.close()
            raise

    def receive(self, timeout):
        if not select.select([self.p.stdout],[],[],timeout)[0]:
            raise TimeoutError('Outer solver deadline')
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f'Solver exited: {self.p.poll()}')
        return json.loads(line)

    def invoke(self, cfg, out, *, timeout=None):
        self.p.stdin.write(json.dumps(dict(config=cfg,out=str(out)))+'\n')
        self.p.stdin.flush()
        return self.receive(cfg['mlwf_seconds']+1200 if timeout is None else timeout)

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill(); self.p.wait()
        for pipe in (self.p.stdin,self.p.stdout):
            pipe.close()
        self.log.close()


def run(args):
    """Freeze development choices before independent four-start confirmation."""
    config = load(args.config)
    pre = Path(args.deeph_dir).resolve()
    out = Path(args.scdm_dir).resolve()
    # Never silently reuse old attempts, endpoints or choices.
    out.mkdir(parents=True, exist_ok=False)
    local = threading.local(); servers = []; lock = threading.Lock()
    julia = args.julia or os.environ.get('AW_JULIA',os.environ.get('AUTOWANNIER_JULIA','julia'))
    try:
        policy=getattr(args,'capacity_policy','legacy')
        if policy=='legacy':
            cs,q,ref,info = prepare(config,pre,load(args.development_kpoints))
        else:
            cs,q,ref,info = prepare(config,pre,load(args.development_kpoints),policy)
        no_scan=info.get('capacity_rule',{}).get('effective_policy')=='none'
        if 'capacity_rule' in info:
            dump(out/'capacity-decision.json',info['capacity_rule'])
        dump(out/'candidates.json',cs)
        dump(out/'development-kpoints.json',q.tolist())
        dump(out/'solver-config.json',cs[0]['config'])
        input_hashes = {name:sha(pre/name) for name in ('hamiltonians_pred.h5','overlaps.h5','info.json',
                        'lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','element.dat')}
        source_files = [*ROOT.glob('*.jl'),* (ROOT/'workflow').glob('*.py'),ROOT/'workflow/solver.jl',
                        ROOT/'jobs/job_scdm_entanglement.jl',ROOT/'autowannier.py']
        source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in source_files}
        dump(out/'run.json',dict(input_sha256=input_hashes,source_sha256=source_hashes,config=config,inputs=str(pre),development_sha256=digest(q.tolist()),
             candidates_sha256=digest(cs),search_seed=SEARCH_SEED,confirmation_seeds=SEEDS,
             screen_seconds=600,confirmation_seconds=3600,**info))

        def solve(cfg, folder, seed, label):
            folder.mkdir(parents=True,exist_ok=False)
            cfg = dict(cfg,mlwf_initial_global_seed=seed)
            dump(folder/'config.json',cfg)
            row = dict(label=label,seed=seed,failed=True,converged=False,config_sha256=digest(cfg),output=str(folder))
            start = time.monotonic()
            try:
                if getattr(local,'server',None) is None:
                    s = Server(pre,out/'solver-config.json',julia,out/f'solver-{threading.get_ident()}.log')
                    local.server = s
                    with lock:
                        servers.append(s)
                answer = local.server.invoke(cfg,folder/'model')
                if not answer['success']:
                    raise RuntimeError(answer['error'])
                r = answer['report']
                if not all(np.isfinite(r[k]) and 0 <= r[k] < 1e-8 for k in CONSTRAINTS):
                    raise ValueError('Invalid endpoint constraints')
                if not np.isfinite(r['Omega']) or not np.isfinite(r['MLWF_projected_gradient_inf']):
                    raise ValueError('Nonfinite objective or gradient')
                pred = Model(folder/'model',mesh=16).bands(q)[:,:ref.shape[1]]
                row.update(failed=False,converged=r['MLWF_converged'],Omega=r['Omega'],
                    gradient=r['MLWF_projected_gradient_inf'],mlwf_seconds=r['MLWF_seconds'],
                    iterations=r['MLWF_iterations_actual'],stop=r['MLWF_stop_reason'],
                    constraints={k:r[k] for k in CONSTRAINTS},
                    endpoint_sha256={n:sha(folder/'model'/n) for n in
                        ('H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json')},
                    development=metrics(ref,pred,info['fermi_level']))
            except Exception as e:
                row['error'] = str(e)
                s = getattr(local,'server',None)
                if s and (isinstance(e,TimeoutError) or s.p.poll() is not None):
                    s.close(); local.server = None
            row['total_seconds'] = time.monotonic()-start
            dump(folder/'receipt.json',row)
            print(label,seed,'failed: '+row['error'] if row['failed'] else row['development']['all_target']['RMS_meV'],flush=True)
            return row

        def screen(item):
            i,c = item
            folder = out/'screen'/f'{i:02d}'
            if c['error']:
                row = dict(label=c['id'],failed=True,converged=False,error=c['error'],seed=SEARCH_SEED)
                dump(folder/'receipt.json',row)
                return row
            return solve(c['config'],folder,SEARCH_SEED,c['id'])

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            if no_scan:
                assert len(cs)==1 and cs[0]['config']['num_wann']==info['target_count']
                rows=[]
                # The fixed branch has no development screen or error-based choice.
                mask=abs(ref-info['fermi_level'])<=2
                choices={metric:0 if not cs[0]['error'] and (metric=='all_target' or mask.any()) else None for metric in METRICS}
            else:
                rows = list(pool.map(screen,enumerate(cs)))
                choices = {metric:choose_error(rows,metric) for metric in METRICS}
            # Freeze configuration choices before fresh four-seed confirmation.
            dump(out/'choices.json',dict(indices=choices,candidate_ids={k:None if i is None else cs[i]['id'] for k,i in choices.items()},screen_sha256=digest(rows)))
            unique = {}; keys = {}
            for i in choices.values():
                if i is not None:
                    cfg = dict(cs[i]['config'],mlwf_seconds=3600.)
                    key = digest(cfg); keys[i] = key; unique[key] = cfg
            tasks = [(k,c,s) for k,c in unique.items() for s in SEEDS]
            endpoints = list(pool.map(lambda t: (t[0],solve(t[1],out/'confirmation'/t[0]/str(t[2]),t[2],t[0])),tasks))
            confirmations = {k:[r for key,r in endpoints if key==k] for k in unique}
        selected = {}
        for metric,i in choices.items():
            if i is None:
                selected[metric] = dict(failed=True,reason='No valid candidate / no reference items')
                continue
            rr = confirmations[keys[i]]; si = choose_omega(rr)
            selected[metric] = dict(candidate_index=i,candidate_id=cs[i]['id'],
                failed=si is None,receipt=None if si is None else rr[si])
            if si is not None:
                # Selected path is directly consumable by bands/evaluate.
                (out/metric).symlink_to(Path(rr[si]['output'])/'model',target_is_directory=True)
        result = dict(screen=rows,confirmations=confirmations,selected=selected,development_only=True,
                      capacity_policy=policy,screen_performed=not no_scan)
        dump(out/'result.json',result)
        return 0 if not selected['all_target']['failed'] else 1
    finally:
        for server in servers:
            if not server.log.closed:
                server.close()
