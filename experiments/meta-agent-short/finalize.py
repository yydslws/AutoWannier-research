"""Freeze all arm repeats, then open blind once, independent of policy/optimizer."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'tools'));from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'));from run import metrics
BASE=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SEARCH=[2026111901,2026111902,2026111903];INIT=[2026111911,2026111912,2026111913]
def freeze():
 if (BASE/'freeze.json').exists():raise ValueError('Already frozen')
 files={};cases=[]
 for m in ['ZrS2','GaS']:
  cfg=HERE/'configs'/f'{m}.json';reg=json.loads(cfg.read_text());files[str(cfg)]=sha(cfg)
  for n,h in reg['input_sha256'].items():assert sha(Path(reg['inputs'])/n)==h
  for seed in SEARCH:
   for arm in ('A','A+','B','C','D'):
    d=BASE/'runs'/m/str(seed)/arm;r=json.loads((d/'complete.json').read_text());assert not r['budget_exceeded']
    assert [x['seed'] for x in r['repeats']]==INIT
    for name in ['winner-selection.json','search-progress.json','complete.json']:files[str(d/name)]=sha(d/name)
    for x in r['repeats']:
     rd=d/f"repeat-{x['seed']}";files[str(rd/'receipt.json')]=sha(rd/'receipt.json')
     if not x['failed']:
      for name in ['config.json','disentangle-report.json','H_k_wann.h5','W_AO.h5','U_optimized.h5']:files[str(rd/name)]=sha(rd/name)
     cases.append(dict(material=m,search_seed=seed,arm=arm,init_seed=x['seed'],failed=x['failed'],output=str(rd),complete=str(d/'complete.json')))
 files[str(HERE/'SUMMARY.md')]=sha(HERE/'SUMMARY.md');files[str(HERE/'configs/blind-kpoints.json')]=sha(HERE/'configs/blind-kpoints.json')
 dump(BASE/'freeze.json',dict(files=files,cases=cases))
def evaluate():
 if (BASE/'blind-opened.json').exists():raise ValueError('Already opened')
 frozen=json.loads((BASE/'freeze.json').read_text())
 for p,h in frozen['files'].items():assert sha(p)==h
 dump(BASE/'blind-opened.json',dict(freeze_sha256=sha(BASE/'freeze.json')))
 q=np.array(json.loads((HERE/'configs/blind-kpoints.json').read_text()));rows=[]
 for m in ['ZrS2','GaS']:
  reg=json.loads((HERE/'configs'/f'{m}.json').read_text());c=reg['config'];ao=AO(reg['inputs']);o=c['common_target_offset'];nt=c['common_target_count'];ref=ao.bands(q)[:,o:o+nt]
  for case in frozen['cases']:
   if case['material']!=m:continue
   row=dict(case);row.pop('complete');row.pop('output');d=Path(case['output']);selected=json.loads((Path(case['complete']).parent/'winner-selection.json').read_text());win=selected['winner']
   row['num_wann']=None if win is None else win['config']['num_wann'];row['theta']=None if win is None else win['theta'];row['action_id']=None if win is None else win['action_id']
   if not case['failed']:
    r=json.loads((d/'disentangle-report.json').read_text());row.update(metrics=metrics(ref,Model(d).bands(q)[:,:nt],ao.ef),gradient=r['MLWF_projected_gradient_inf'],converged=r['MLWF_converged'],Omega=r['Omega'])
   else:row.update(metrics=None,gradient=None,converged=False)
   rows.append(row);dump(BASE/'blind-results.json',rows)
 summary={}
 for m in ['ZrS2','GaS']:
  summary[m]={}
  reps={};near={};failures={};candidate_rates={}
  for arm in ('A','A+','B','C','D'):
   rr=[x for x in rows if x['material']==m and x['arm']==arm];values=[];nvalues=[]
   for seed in SEARCH:
    ss=[x for x in rr if x['search_seed']==seed]
    values.append(float(np.median([float('inf') if x['failed'] else x['metrics']['all_target']['RMS_meV'] for x in ss])))
    nvalues.append(float(np.median([float('inf') if x['failed'] else x['metrics']['Ef_pm2']['RMS_meV'] for x in ss])))
   reps[arm]=values;near[arm]=nvalues;failures[arm]=sum(x['failed'] for x in rr)
   ledgers=[json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text()) for seed in SEARCH]
   attempts=sum(x['attempts'] for x in ledgers);invalid=sum(x['failures'] for x in ledgers)
   candidate_rates[arm]=invalid/attempts if attempts else 1.
   summary[m][arm]=dict(search_representatives=[v if np.isfinite(v) else None for v in values],median_RMS_meV=float(np.median(values)) if np.isfinite(np.median(values)) else None,failures=failures[arm],converged=sum(x['converged'] for x in rr),total=9,candidate_failure_rate=candidate_rates[arm],candidate_failures=invalid,candidate_attempts=attempts)
  a=np.median(reps['A']);d=np.median(reps['D']);improved=sum(y<x for x,y in zip(reps['A'],reps['D']));guard=all(np.isfinite(x) and np.isfinite(y) and y<=max(1.2*x,x+.2) for x,y in zip(near['A'],near['D']))
  passed=bool(np.isfinite(a) and a>0 and np.isfinite(d) and d<=.7*a and improved>=2 and guard and failures['D']<=failures['A'] and candidate_rates['D']<=candidate_rates['A'])
  summary[m]['success']=dict(passed=passed,relative_reduction=None if not np.isfinite(a+d) or a==0 else float(1-d/a),paired_improved=improved,near_guard_satisfied=guard,candidate_failure_rate_guard=candidate_rates['D']<=candidate_rates['A'],finalist_failure_rate_guard=failures['D']<=failures['A'],diagnostic_agent_beats_C=bool(np.median(reps['D'])<np.median(reps['C'])),D_beats_Aplus=bool(np.median(reps['D'])<np.median(reps['A+'])))
 dump(BASE/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':freeze() if sys.argv[1]=='freeze' else evaluate()
