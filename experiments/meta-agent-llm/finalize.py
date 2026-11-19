"""Freeze all 30 selections and 90 receipts before one blind opening."""
from common import *
def freeze():
 if (BASE/'freeze.json').exists():raise ValueError('Already frozen')
 files={};cases=[];p=json.loads((HERE/'configs/protocol.json').read_text())
 for m in ['ZrS2','GaS']:
  reg=registration(m)
  for seed in SEARCH:
   for arm in ARMS:
    d=BASE/'runs'/m/str(seed)/arm;r=json.loads((d/'complete.json').read_text());progress=json.loads((d/'search-progress.json').read_text())
    assert not r['budget_exceeded'] and r['search_seconds']<=1250 and r['attempts']==len(progress['events'])<=24
    assert [x['seed'] for x in r['repeats']]==INIT
    for e in progress['events']:
     if e.get('config'):assert e['config']['mlwf_iterations']==p['short_steps'] and e['config']['mlwf_seconds']==p['short_seconds']
    if r['winner']:
     assert r['winner']['qualified']
     if arm!='A':assert r['winner']['metrics']['Ef_pm2']['RMS_meV']<=r['near_guard']
     best=min((e for e in progress['events'] if e['qualified']),key=lambda e:e['metrics']['all_target']['RMS_meV']);assert best['index']==r['winner']['index']
    for n in ['winner-selection.json','search-progress.json','complete.json']:files[str(d/n)]=sha(d/n)
    for x in r['repeats']:
     rd=d/f"repeat-{x['seed']}";files[str(rd/'receipt.json')]=sha(rd/'receipt.json')
     if not x['failed']:
      for n in ['config.json','disentangle-report.json','H_k_wann.h5','W_AO.h5','U_optimized.h5']:files[str(rd/n)]=sha(rd/n)
     cases.append(dict(material=m,search_seed=seed,arm=arm,init_seed=x['seed'],failed=x['failed'],output=str(rd),selection=str(d/'winner-selection.json')))
 for path in [HERE/'SUMMARY.md',HERE/'prompt.txt',*list((HERE/'configs').glob('*.json'))]:files[str(path)]=sha(path)
 for path in (BASE/'api').glob('*/*.json'):files[str(path)]=sha(path)
 files[str(BASE/'api/ledger.json')]=sha(BASE/'api/ledger.json')
 dump(BASE/'freeze.json',dict(files=files,cases=cases))
def evaluate_blind():
 if (BASE/'blind-opened.json').exists():raise ValueError('Blind already opened')
 frozen=json.loads((BASE/'freeze.json').read_text())
 for path,h in frozen['files'].items():assert sha(path)==h
 dump(BASE/'blind-opened.json',dict(freeze_sha256=sha(BASE/'freeze.json')))
 q=np.array(json.loads((HERE/'configs/blind-kpoints.json').read_text()));rows=[]
 for m in ['ZrS2','GaS']:
  r=registration(m);b=r['config'];ao=AO(r['inputs']);ref=ao.bands(q)[:,b['common_target_offset']:b['common_target_offset']+b['common_target_count']]
  for case in frozen['cases']:
   if case['material']!=m:continue
   row={k:v for k,v in case.items() if k not in ['output','selection']};s=json.loads(Path(case['selection']).read_text());w=s['winner'];row['config']=None if w is None else w['config']
   if not case['failed']:
    d=Path(case['output']);report=json.loads((d/'disentangle-report.json').read_text());endpoint(report);row.update(metrics=evaluate(d,q,ref,w['config']),gradient=report['MLWF_projected_gradient_inf'],converged=report['MLWF_converged'])
   else:row.update(metrics=None,gradient=None,converged=False)
   rows.append(row);dump(BASE/'blind-results.json',rows)
 summary={}
 for m in ['ZrS2','GaS']:
  arms={}
  for a in ARMS:
   rr=[r for r in rows if r['material']==m and r['arm']==a];vals={};near={}
   for seed in SEARCH:
    ss=[r for r in rr if r['search_seed']==seed];vals[seed]=float(np.median([float('inf') if r['failed'] else r['metrics']['all_target']['RMS_meV'] for r in ss]));near[seed]=float(np.median([float('inf') if r['failed'] else r['metrics']['Ef_pm2']['RMS_meV'] for r in ss]))
   ledger=[json.loads((BASE/'runs'/m/str(s)/a/'complete.json').read_text()) for s in SEARCH];attempts=sum(r['attempts'] for r in ledger);failed=sum(r['failures'] for r in ledger)
   arms[a]=dict(values=vals,near=near,median=float(np.median(list(vals.values()))),final_failures=sum(r['failed'] for r in rr),converged=sum(r['converged'] for r in rr),candidate_failure_rate=failed/attempts if attempts else 1.,candidate_attempts=attempts,candidate_failures=failed,charged_seconds=sum(r['charged_seconds'] for r in ledger),api_seconds=sum(r['api_seconds'] for r in ledger))
  comparisons={};e=arms['E']
  for comparator in ['A+','D']:
   a=arms[comparator];finite=np.isfinite(e['median']) and np.isfinite(a['median']) and a['median']>0;improved=sum(e['values'][s]<a['values'][s] for s in SEARCH);guard=all(np.isfinite(e['near'][s]) and np.isfinite(a['near'][s]) and e['near'][s]<=max(1.2*a['near'][s],a['near'][s]+.2) for s in SEARCH);failure=e['final_failures']<=a['final_failures'] and e['candidate_failure_rate']<=a['candidate_failure_rate']
   comparisons[comparator]=dict(passed=bool(finite and e['median']<=.7*a['median'] and improved>=2 and guard and failure),relative_reduction=float(1-e['median']/a['median']) if finite else None,paired_improved=improved,near_guard=guard,failure_guard=failure)
  summary[m]=dict(arms=arms,comparisons=comparisons,passed=all(x['passed'] for x in comparisons.values()))
 # JSON cannot encode infinities. Keep failed seed slots as null plus status.
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,float) and not np.isfinite(x):return None
  return x
 dump(BASE/'summary.json',clean(summary));print(json.dumps(clean(summary),indent=2))
if __name__=='__main__':freeze() if sys.argv[1]=='freeze' else evaluate_blind()
