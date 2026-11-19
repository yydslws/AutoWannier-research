"""Two explicit phases: freeze every finalist, then open blind points exactly once."""
import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
from metrics import AO,development
from prepare import ROOT,MATERIALS,REQUIRED,dump,digest

SEARCH_SEEDS=(2026111901,2026111902,2026111903)


def cases(base):
    for material in ('ZrS2','GaS'):
        for seed in SEARCH_SEEDS:
            for arm in 'ABCD':
                p=base/'formal'/material/str(seed)/arm/'finalists.json'
                if not p.exists():raise ValueError('Formal arm incomplete: '+str(p))
                yield material,seed,arm,p,json.loads(p.read_text())


def freeze(base):
    out=base/'finalist-freeze.json'
    if out.exists():raise ValueError('Finalists already frozen')
    files={}
    for material,seed,arm,p,record in cases(base):
        if len(record['repeats'])!=3:raise ValueError('Need all three repeat outcomes, including failures')
        files[str(p)]=digest(p)
        selection=p.parent/'winner-selection.json'
        if record['winner']:
            files[str(selection)]=digest(selection)
            selected=json.loads(selection.read_text())
            if selected['winner']!=record['winner'] or selected.get('search_use_MLWF') is not False:
                raise ValueError('Frozen SMV-only selection differs from finalist')
        entries=record['repeats']+([record['winner']] if record['winner'] else [])
        for item in entries:
            if item.get('failed'):continue
            directory=Path(item['output'])
            for name in ('config.json','H_k_wann.h5','disentangle-report.json'):
                f=directory/name;files[str(f)]=digest(f)
            if (directory/'S_k_wann.h5').exists():files[str(directory/'S_k_wann.h5')]=digest(directory/'S_k_wann.h5')
    files[str(base/'cap-receipt.json')]=digest(base/'cap-receipt.json')
    for material in ('ZrS2','GaS'):
        for name in (*REQUIRED,'input-receipt.json'):
            f=base/'inputs'/material/name;files[str(f)]=digest(f)
    dump(out,dict(files=files,all_arms_frozen=True,blind_opened=False))
    print(out)


def finite_median(values):return float(np.median(values))
def serial(x):
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,list):return [serial(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x


def evaluate(base):
    frozen=base/'finalist-freeze.json';manifest=json.loads(frozen.read_text())
    for name,sha in manifest['files'].items():
        if digest(Path(name))!=sha:raise ValueError('Frozen finalist changed: '+name)
    opened=base/'blind-opened.json'
    if opened.exists():raise ValueError('Blind already opened; preserve partial results and audit recovery')
    pointfile=ROOT/'experiments/meta-agent/configs/blind-kpoints.json'
    dump(opened,dict(finalist_manifest_sha256=digest(frozen),point_sha256=digest(pointfile)))
    points=np.array(json.loads(pointfile.read_text()));results={};references={}
    for material,seed,arm,p,record in cases(base):
        inputs=base/'inputs'/material
        if material not in references:
            offset,count,_=MATERIALS[material]
            references[material]=AO(inputs).bands(points)[:,offset:offset+count]
        repeats=[];all_scores=[];near_scores=[]
        for item in record['repeats']:
            row=dict(initialization_seed=item['initialization_seed'],failed=item.get('failed',False))
            if not row['failed']:
                try:
                    m=development(material,inputs,Path(item['output']),points,
                        record['winner']['action']['registered_model_offset'],references[material])
                    m['split']='blind';row['metrics']=m
                except (ValueError,KeyError,OSError) as e:row.update(failed=True,reason=str(e))
            repeats.append(row)
            all_scores.append(math.inf if row['failed'] else row['metrics']['all_target']['RMS_meV'])
            near_scores.append(math.inf if row['failed'] else row['metrics']['Ef_pm2']['RMS_meV'])
        root=p.parent;ledger=json.loads((root/'ledger.json').read_text())
        search_events=[e for e in ledger['events'] if e['phase']=='search']
        invalid=sum(e['invalid_candidates'] for e in search_events)
        attempts=ledger['evaluations'];failed_repeats=sum(r['failed'] for r in repeats)
        row=dict(repeats=repeats,all_target_median_meV=finite_median(all_scores),
            near_median_meV=finite_median(near_scores),search_attempts=attempts,
            invalid_candidates=invalid,failed_repeats=failed_repeats,
            failure_rate=(invalid+failed_repeats)/(attempts+3),
            development_guard=record.get('near_guard_meV'),
            winner_development=record['winner']['metrics'] if record['winner'] else None,
            winner_action=record['winner']['action'] if record['winner'] else None,
            actual_elapsed_seconds=ledger['events'][-1]['elapsed_seconds'],
            final_mlwf_strict_converged=sum(not r['failed'] and r['metrics'].get('mlwf_converged') is True for r in repeats),
            final_smv_strict_converged=sum(not r['failed'] and r['metrics']['smv_residual']<=1e-7 for r in repeats),
            final_mlwf_gradients=[r.get('metrics',{}).get('gradient') for r in repeats],
            capacity_control_development=[s for s in record['stages'] if 'metrics' in s and s['metrics']['model_num_wann']==MATERIALS[material][1]])
        results.setdefault(material,{}).setdefault(str(seed),{})[arm]=row
        dump(base/'blind-progress.json',serial(results))
    assessment={}
    for material,seeds in results.items():
        arm_medians={arm:finite_median([s[arm]['all_target_median_meV'] for s in seeds.values()]) for arm in 'ABCD'}
        a=arm_medians['A'];d=arm_medians['D']
        reduction=1-d/a if math.isfinite(a) and math.isfinite(d) and a>0 else None
        paired=sum(s['D']['all_target_median_meV']<s['A']['all_target_median_meV'] for s in seeds.values())
        no_extra_failures=all(s['D']['failure_rate']<=s['A']['failure_rate'] for s in seeds.values())
        development_guard=all(s['D']['winner_development'] is not None and
            s['D']['winner_development']['Ef_pm2']['RMS_meV']<=s['D']['development_guard'] for s in seeds.values())
        blind_guard=all(s['D']['near_median_meV']<=max(1.2*s['A']['near_median_meV'],s['A']['near_median_meV']+.2) for s in seeds.values())
        assessment[material]=dict(arm_medians_meV=arm_medians,relative_reduction=reduction,
            paired_improvements=paired,no_extra_failures=no_extra_failures,
            development_guard_satisfied=development_guard,blind_near_guard_satisfied=blind_guard,
            primary_pass=(reduction is not None and reduction>=.30 and paired>=2 and no_extra_failures and development_guard and blind_guard),
            diagnostic_agent_beats_random_discrete=d<arm_medians['C'])
    dump(base/'blind-results.json',serial(dict(assessment=assessment,results=results,
        nonfinite_note='null score means failed/unusable model, treated as infinity, never dropped')))
    print(json.dumps(serial(assessment),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','evaluate']);args=p.parse_args()
    base=Path(os.environ.get('AW_META_ROOT',str(Path(os.environ['AW_DATA'])/'meta-agent')))
    (freeze if args.phase=='freeze' else evaluate)(base)
