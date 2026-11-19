"""Freeze every trajectory/selected model before fresh blind evaluation once."""
from common import *

def freeze():
 assert not (BASE/'freeze.json').exists();files={};cases=[]
 def add(p):files[str(p)]=sha(p)
 for m in ['ZrS2','GaS']:
  registration(m)
  for seed in SEARCH:
   assert (BASE/'runs'/m/str(seed)/'complete.json').exists()
   for arm in ARMS:
    d=BASE/'runs'/m/str(seed)/arm;r=json.loads((d/'complete.json').read_text());add(d/'complete.json');add(d/'search-progress.json')
    assert r['attempts']==6 and not r['budget_exceeded'];w=r['winner']
    for e in r['events']:
     assert [x['seed'] for x in e['receipts']]==INIT
     for x in e['receipts']:
      cd=d/f"candidate-{e['index']}"/f"init-{x['seed']}";add(cd/'receipt.json')
      if not x['failed']:
       for filename in ['config.json','disentangle-report.json','H_k_wann.h5','W_AO.h5','U_optimized.h5']:add(cd/filename)
    if w:
     assert w['qualified'];assert w['index']==min((e for e in r['events'] if e['qualified']),key=lambda e:e['aggregate']['all_target_RMS_meV'])['index']
    for i in INIT:
     receipt=None if w is None else next(x for x in w['receipts'] if x['seed']==i)
     path=None if w is None else d/f"candidate-{w['index']}"/f'init-{i}'
     failed=receipt is None or receipt['failed']
     if not failed:
      for n in ['config.json','disentangle-report.json','H_k_wann.h5','W_AO.h5','U_optimized.h5']:add(path/n)
     cases.append(dict(material=m,search_seed=seed,arm=arm,init_seed=i,failed=failed,output=None if path is None else str(path),config=None if w is None else w['config']))
  rpath=BASE/'reference'/m/'complete.json';add(rpath);r=json.loads(rpath.read_text())
  for x in r['receipts']:
   d=BASE/'reference'/m/f"init-{x['seed']}";add(d/'receipt.json')
   if not x['failed']:
    for n in ['config.json','disentangle-report.json','H_k_wann.h5','W_AO.h5','U_optimized.h5']:add(d/n)
   cases.append(dict(material=m,search_seed=None,arm='fixed_transfer',init_seed=x['seed'],failed=x['failed'],output=str(d),config=r['config']))
 for p in [HERE/'SUMMARY.md',HERE/'prompt.txt',*(HERE/'configs').glob('*.json')]:add(p)
 for p in (BASE.parent/'meta-agent-llm-20261119/api').rglob('*.json'):add(p)
 dump(BASE/'freeze.json',dict(files=files,cases=cases))

def evaluate_blind():
 assert not (BASE/'blind-opened.json').exists();f=json.loads((BASE/'freeze.json').read_text())
 for p,h in f['files'].items():assert sha(p)==h,p
 dump(BASE/'blind-opened.json',dict(freeze_sha256=sha(BASE/'freeze.json')))
 q=np.array(json.loads((HERE/'configs/blind-kpoints.json').read_text()));rows=[]
 for m in ['ZrS2','GaS']:
  r=registration(m);c=r['config'];ao=AO(r['inputs']);o=c['common_target_offset'];n=c['common_target_count'];ref=ao.bands(q)[:,o:o+n]
  for case in f['cases']:
   if case['material']!=m:continue
   row=dict(case);d=row.pop('output');cfg=row['config']
   if not row['failed']:
    rr=json.loads((Path(d)/'disentangle-report.json').read_text());endpoint(rr);row.update(metrics=evaluate(d,q,ref,cfg),converged=rr['MLWF_converged'],gradient=rr['MLWF_projected_gradient_inf'])
   else:row.update(metrics=None,converged=False,gradient=None)
   rows.append(row)
 dump(BASE/'blind-results.json',rows)
 summarize(rows,q)

def summarize(rows,q):
 summary={}
 for m in ['ZrS2','GaS']:
  r=registration(m);c=r['config'];ao=AO(r['inputs']);o=c['common_target_offset'];n=c['common_target_count'];ref=ao.bands(q)[:,o:o+n]
  arms={}
  for arm in ARMS:
   rr=[x for x in rows if x['material']==m and x['arm']==arm];vals=[];near=[];baseline=[];base_near=[];invalid=0;charged=0.
   for seed in SEARCH:
    ss=[x for x in rr if x['search_seed']==seed];vals.append(float(np.median([float('inf') if x['failed'] else x['metrics']['all_target']['RMS_meV'] for x in ss])));near.append(float(np.median([float('inf') if x['failed'] else x['metrics']['Ef_pm2']['RMS_meV'] for x in ss])))
    ledger=json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text());invalid+=ledger['failures'];charged+=ledger['charged_seconds']
    # Baseline uses the same fresh blind points after selection is frozen.
    e=ledger['events'][0];basevals=[];basen=[]
    for x in e['receipts']:
     if x['failed']:basevals.append(float('inf'));basen.append(float('inf'))
     else:
      met=evaluate(Path(x['output']),q,ref,e['config']);basevals.append(met['all_target']['RMS_meV']);basen.append(met['Ef_pm2']['RMS_meV'])
    baseline.append(float(np.median(basevals)));base_near.append(float(np.median(basen)))
   arms[arm]=dict(values=vals,near=near,median=float(np.median(vals)),final_failures=sum(x['failed'] for x in rr),converged=sum(x['converged'] for x in rr),candidate_failures=invalid,candidate_attempts=18,charged_seconds=charged,baseline=baseline,baseline_near=base_near)
  b=arms['B'];e=arms['E'];finite=np.isfinite(b['median']+e['median']) and b['median']>0
  improved=sum(np.isfinite(x+y) and x-y>=max(1e-6,abs(x)*1e-6) for x,y in zip(b['values'],e['values']))
  guard=all(np.isfinite(x+y) and y<=max(1.2*x,x+.2) for x,y in zip(b['near'],e['near']));fail=e['candidate_failures']<=b['candidate_failures'] and e['final_failures']<=b['final_failures']
  summary[m]=dict(arms=arms,relative_reduction=float(1-e['median']/b['median']) if finite else None,paired_improved=improved,near_guard=guard,failure_guard=fail,passed=bool(finite and e['median']<=.7*b['median'] and improved>=2 and guard and fail))
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  if isinstance(x,float) and not np.isfinite(x):return None
  return x
 dump(BASE/'summary.json',clean(summary));print(json.dumps(clean(summary),indent=2))
if __name__=='__main__':
 if sys.argv[1]=='all':freeze();evaluate_blind()
 elif sys.argv[1]=='freeze':freeze()
 else:evaluate_blind()
