"""Budgeted four-arm search. Development only; exports frozen finalists, never blind scores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from catalog import gap_scores
from metrics import AO, development
from policy import RuleAgent, RandomAgent, validate_proposal
from prepare import ROOT, MATERIALS, SEEDS, dump, digest


class Ledger:
    def __init__(self,path,seconds,evaluations=24):
        self.path=path;self.limit=seconds;self.max_evals=evaluations
        self.started=time.monotonic();self.events=[];self.evaluations=0
    def remaining(self):
        return dict(seconds=max(0.,self.limit-(time.monotonic()-self.started)),
                    evaluations=max(0,self.max_evals-self.evaluations))
    def record(self,event,evaluations=0):
        self.evaluations+=evaluations
        if self.evaluations>self.max_evals:raise ValueError('Evaluation accounting exceeded preregistration')
        self.events.append(dict(event,elapsed_seconds=time.monotonic()-self.started))
        dump(self.path,dict(limit_seconds=self.limit,evaluations=self.evaluations,
            remaining=self.remaining(),events=self.events))


def invoke(config,inputs,out,timeout):
    out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',config)
    start=time.monotonic()
    with (out/'solve.log').open('w') as log:
        try:
            p=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),
                str(ROOT/'sparse_calc_scdm_frozen_band.jl'),'--config',str(out/'config.json'),
                '--deeph_dir',str(inputs),'--scdm_dir',str(out)],stdout=log,
                stderr=subprocess.STDOUT,timeout=max(.01,timeout))
            rc=p.returncode
        except subprocess.TimeoutExpired:rc=124
    report={}
    for name in ('window-search.json','window-search-progress.json'):
        if (out/name).exists():
            report=json.loads((out/name).read_text());break
    history=report.get('history',[])
    numerical=report.get('numerical_diagnostics',[])
    attempted=min(config.get('window_search_evaluations',1),max(1,len(history)+(rc!=0)))
    invalid=sum(not h['valid'] or (i<len(numerical) and not numerical[i].get('near_guard_satisfied',True))
                for i,h in enumerate(history))
    result=dict(returncode=rc,seconds=time.monotonic()-start,
        evaluations=attempted,invalid_candidates=invalid+max(0,attempted-len(history)),
        solver_failures=sum(not x.get('valid',False) and x.get('reason')!='infeasible_windows' for x in numerical),
        report=report,output=str(out))
    dump(out/'process-receipt.json',result)
    return result


def run(material,arm,seed,cap):
    if seed not in (2026111901,2026111902,2026111903):raise ValueError('Unregistered search seed')
    base=Path(os.environ.get('AW_META_ROOT',str(Path(os.environ['AW_DATA'])/'meta-agent')));inputs=base/'inputs'/material
    out=base/'formal'/material/str(seed)/arm
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((ROOT/'experiments/window-search/configs'/f'{material}-auto.json').read_text())
    catalog_path=ROOT/'experiments/meta-agent/configs'/f'{material}-catalog.json'
    catalog=json.loads(catalog_path.read_text())
    for name,sha in catalog['input_sha256'].items():
        if digest(inputs/name)!=sha:raise ValueError('Frozen catalog input mismatch')
    input_receipt=json.loads((inputs/'input-receipt.json').read_text())
    for name,sha in input_receipt.get('sha256',{}).items():
        if digest(inputs/name)!=sha:raise ValueError('Input differs from copied-input receipt')
    budget=3600
    ledger=Ledger(out/'ledger.json',budget)
    cfg.update(window_search_defer_test=True,use_MLWF=False,mlwf_seconds=cap,mlwf_f_tol=0,
               mlwf_initial_global_seed=seed,window_search_continue_on_failure=True)
    points=np.array(cfg['window_search_train_kpoints'])
    offset,count,_=MATERIALS[material]
    ao=AO(inputs);reference=ao.bands(points)[:,offset:offset+count]
    dump(out/'run-receipt.json',dict(material=material,arm=arm,seed=seed,cap=cap,
        catalog_sha256=digest(catalog_path),input_receipt=input_receipt,
        code_root=str(ROOT),budget_seconds=budget,science_threads=1,pbs_cpus=24))
    # Reserve three independently initialized finalists, including startup/diagnostics.
    reserve=3*(cap+40+180)
    ledger.record(dict(phase='common_AO_development',seconds=time.monotonic()-ledger.started))
    guard=None
    if arm!='A':
        path=base/'formal'/material/str(seed)/'A'/'finalists.json'
        a=json.loads(path.read_text())
        if a['winner'] is None:
            ledger.record(dict(phase='blocked_reference',reason='Paired A has no usable development reference'))
            dump(out/'finalists.json',dict(material=material,arm=arm,search_seed=seed,winner=None,
                repeats=[dict(initialization_seed=s,failed=True,reason='Paired A failed') for s in SEEDS],
                stages=[],near_guard_meV=None,split='development',blind_opened=False))
            return
        near=a['winner']['metrics']['Ef_pm2']['RMS_meV'];guard=max(1.2*near,near+.2)
        cfg.update(window_search_objective='common_target_rms',common_target_offset=offset,
                   common_target_count=count,near_guard_meV=guard)
    agent=RuleAgent() if arm=='D' else RandomAgent(seed)
    observation={};history=[];winner=None;stage_records=[]
    stages=1 if arm in ('A','B') else 3
    for stage in range(stages):
        remaining=ledger.remaining();available=remaining['seconds']-reserve
        if available<=0 or remaining['evaluations']<=0:break
        proposal=validate_proposal(agent.propose(observation,catalog['actions'],history,remaining),catalog['actions'])
        action=next(a for a in catalog['actions'] if a['id']==proposal.action_id)
        n=min(24 if arm in ('A','B') else 8,remaining['evaluations'])
        c=dict(cfg,target_orbitals=action['target_orbitals'],num_wann=action['num_wann'],
               semicore_min_bands=action['semicore_min_bands'],
               registered_model_offset=action['registered_model_offset'],
               window_search='random' if arm=='A' else 'de',window_search_seed=seed+100*stage,
               window_search_population=4,window_search_evaluations=n,
               window_search_max_seconds=max(.01,available-180))
        ledger.record(dict(phase='proposal',stage=stage,action_id=action['id'],reason=proposal.reason,
                           observation=observation,remaining=remaining))
        stage_seconds=available/(stages-stage)
        c['window_search_max_seconds']=max(.01,stage_seconds-180)
        result=invoke(c,inputs,out/f'stage-{stage}',stage_seconds)
        ledger.record(dict(phase='search',stage=stage,action_id=action['id'],
                           **{k:v for k,v in result.items() if k!='report'}),result['evaluations'])
        entry=dict(action_id=action['id'],reason=proposal.reason,returncode=result['returncode'])
        if result['returncode']==0:
            try:
                m=development(material,inputs,Path(result['output']),points,action['registered_model_offset'],reference)
                entry['metrics']=m
                if guard is None or m['Ef_pm2']['RMS_meV']<=guard:
                    if winner is None or m['all_target']['RMS_meV']<winner['metrics']['all_target']['RMS_meV']:
                        winner=dict(config=dict(c,window_search='default',window_parameters=result['report']['best_theta']),
                                    action=action,metrics=m,output=result['output'])
            except (ValueError,KeyError,OSError) as e:entry['diagnostic_failure']=str(e)
        history.append(entry);stage_records.append(entry)
        weights=winner['metrics']['per_band_error2_meV2'] if winner else np.ones(count).tolist()
        observation=dict(projection_gap_scores=gap_scores(catalog,weights),
                         previous_result=entry,split='development')
        ledger.record(dict(phase='diagnostics',stage=stage))
    # Freeze development choice before any final localization. No MLWF-based reselection.
    dump(out/'winner-selection.json',dict(winner=winner,stages=stage_records,
        near_guard_meV=guard,split='development',blind_opened=False,
        search_use_MLWF=False,final_mlwf_seconds=cap))
    # Repeats are stability measurements; never choose among them.
    repeats=[]
    for i,init_seed in enumerate(SEEDS):
        item=dict(initialization_seed=init_seed)
        if winner is None or ledger.remaining()['seconds']<=0:
            item.update(failed=True,reason='No qualified winner or budget exhausted')
        else:
            c=dict(winner['config'],use_MLWF=True,mlwf_initial_global_seed=init_seed)
            r=invoke(c,inputs,out/f'repeat-{init_seed}',ledger.remaining()['seconds']/(3-i))
            item.update(returncode=r['returncode'],output=r['output'],failed=r['returncode']!=0)
            if not item['failed']:
                try:item['metrics']=development(material,inputs,Path(r['output']),points,winner['action']['registered_model_offset'],reference)
                except (ValueError,KeyError,OSError) as e:item.update(failed=True,reason=str(e))
        repeats.append(item);ledger.record(dict(phase='repeat',**item))
    dump(out/'finalists.json',dict(material=material,arm=arm,search_seed=seed,
        winner=winner,repeats=repeats,stages=stage_records,near_guard_meV=guard,
        split='development',blind_opened=False,remaining=ledger.remaining()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('material',choices=['ZrS2','GaS'])
    p.add_argument('arm',choices=list('ABCD'));p.add_argument('--seed',required=True,type=int)
    p.add_argument('--cap-receipt',type=Path,required=True);args=p.parse_args()
    receipt=json.loads(args.cap_receipt.read_text())
    if receipt.get('protocol')!='smv-search-v2':raise ValueError('Requires frozen v2 phase/budget receipt')
    run(args.material,args.arm,args.seed,receipt['final_mlwf_seconds'])
