"""Audit/freeze all decisions, open the fresh holdout once, format saved results."""
from common import *
from space import sample,proposal

def audit():
 ledger=load(BASE/'api/ledger.json') if (BASE/'api/ledger.json').exists() else dict(calls=[],charged_upper_usd=0.)
 assert len(ledger['calls'])<=60 and ledger['charged_upper_usd']<40
 assert not (BASE/'API-STOP.json').exists()
 assert all(x['status']!='inflight' for x in ledger['calls'])
 tags=set();request_checks=[]
 allow={'material','objective','initialization_seed','legal_space','physical_Ef','L','U','shell_projection','baselines','baseline_selected','history','remaining_evaluations'}
 for call in ledger['calls']:
  tag=call['tag'];assert tag not in tags;tags.add(tag)
  prefix,m,arm,idx=tag.split('/');i=int(idx)
  assert prefix=='five20261122' and m in MATERIALS and arm=='E' and 0<=i<12
  req=load(BASE/'api'/f"{call['index']:04d}"/'request.json')
  assert set(req)=={'model','reasoning','input','max_output_tokens','store'}
  assert req['model']=='gpt-6.1-sol' and req['reasoning']==dict(effort='medium') and req['store'] is False
  assert len(req['input'])==2 and req['input'][0]==dict(role='system',content=(HERE/'prompt.txt').read_text())
  payload=json.loads(req['input'][1]['content'])
  assert set(payload)==allow and payload['material']==m and payload['remaining_evaluations']==12-i
  assert payload==load(BASE/'search'/m/'E'/f'payload-{i:02d}.json')
  events=load(BASE/'search'/m/'E/complete.json')['events']
  expected=[dict(index=e['index'],proposal=e['proposal'],diagnosis=e['explanation'].get('diagnosis'),hypothesis=e['explanation'].get('hypothesis'),reason=e['explanation'].get('reason'),observation=observation(e['receipt'])) for e in events[:i]]
  assert payload['history']==expected
  r=registration(m);assert payload['legal_space']==r['space'] and payload['shell_projection']==r['shell_projection']
  b=load(BASE/'baselines'/m/'complete.json')
  assert payload['baselines']=={a:dict(config=proposal(r['configs'][a],r),observation=observation(v)) for a,v in b['arms'].items()}
  request_checks.append(dict(tag=tag,own_history=True,model=req['model'],effort='medium',wire_sha256=sha(BASE/'api'/f"{call['index']:04d}"/'request.json')))
 for m in MATERIALS:
  r=verify_inputs(m)
  assert sha(BASE/'metadata'/m/'spectra.npz')==r['reference_sha256']
  rng=np.random.default_rng(2026112200+MATERIALS.index(m))
  for arm in ['E','R']:
   x=load(BASE/'search'/m/arm/'complete.json')
   assert len(x['events'])==12 and x['attempts']==12 and x['charged_science_seconds']==7200
   for i,e in enumerate(x['events']):
    assert e['index']==i and e['receipt']['seed']==SEARCH_SEED
    if arm=='R':
     p,draws=sample(r,rng);assert e['proposal']==p and e['structural_random_draws']==draws
  x=load(BASE/'confirm'/m/'complete.json')
  assert x['choices_sha256']==sha(BASE/'choices.json')
  frozen=load(BASE/'choices.json')['materials'][m]['methods']
  for method,info in x['methods'].items():
   if frozen[method] is None:assert info['failed_selection'];continue
   assert info['config']==frozen[method]
   assert [v['seed'] for v in info['receipts']]==CONFIRM_SEEDS
   for v in info['receipts']:
    assert v['config']==dict(frozen[method],mlwf_initial_global_seed=v['seed'])
 for p,h in load(BASE/'choices.json')['files'].items():assert sha(p)==h
 reg=load(HERE/'registration.json')
 for n,h in reg['solver_file_sha256'].items():assert sha(ROOT/n)==h
 assert sha(HERE/'README.md')==reg['protocol_sha256'] and sha(HERE/'prompt.txt')==reg['prompt_sha256']
 result=dict(passed=True,actual_API_calls=len(ledger['calls']),charged_upper_usd=ledger['charged_upper_usd'],billed_matched_usd=sum(x.get('billed_usd',0.) for x in ledger['calls']),billing_matched_calls=sum('billed_usd' in x for x in ledger['calls']),request_checks=request_checks,search_attempts=120,confirmations_verified=True,random_replayed=True)
 dump(BASE/'audit.json',result);return result

def freeze():
 assert not (BASE/'freeze.json').exists()
 audit();files={};cases=[]
 for folder in ['baselines','search','confirm','api','metadata']:
  for p in (BASE/folder).rglob('*'):
   if p.is_file() and p.suffix in ['.json','.h5','.npz','.txt']:files[str(p)]=sha(p)
 for p in [HERE/'registration.json',HERE/'README.md',HERE/'prompt.txt',HERE/'blind-kpoints.json',BASE/'choices.json',BASE/'source.json',BASE/'audit.json']:files[str(p)]=sha(p)
 for m in MATERIALS:
  info=load(BASE/'confirm'/m/'complete.json')
  for method,x in info['methods'].items():
   if x.get('failed_selection'):
    cases.extend(dict(material=m,method=method,seed=seed,failed=True,output=None) for seed in CONFIRM_SEEDS)
   else:
    cases.extend(dict(material=m,method=method,seed=v['seed'],failed=v['failed'],output=v['output'],config=x['config'],development_metrics=v.get('metrics'),converged=v.get('converged',False),gradient=v.get('gradient')) for v in x['receipts'])
 assert len(cases)==45
 dump(BASE/'freeze.json',dict(files=files,cases=cases,source=load(BASE/'source.json'),blind_reference_evaluated=False))

def blind():
 out=BASE/'holdout-evaluation';out.mkdir(exist_ok=False)
 f=load(BASE/'freeze.json')
 for p,h in f['files'].items():assert sha(p)==h
 reg=load(HERE/'registration.json');assert sha(HERE/'blind-kpoints.json')==reg['blind']['sha256']
 dump(out/'opened.json',dict(freeze_sha256=sha(BASE/'freeze.json'),blind_sha256=reg['blind']['sha256'],single_opening=True))
 q=np.array(load(HERE/'blind-kpoints.json'));assert q.shape==(1000,3)
 rows=[];evaluated={}
 for m in MATERIALS:
  r=verify_inputs(m);ao=AO(r['inputs']);c=r['config'];o,n=c['common_target_offset'],c['common_target_count'];reference=ao.bands(q)[:,o:o+n]
  for case in f['cases']:
   if case['material']!=m:continue
   row=dict(case)
   if not case['failed']:
    output=case['output']
    if output not in evaluated:
     pred=Model(Path(output)/'model',mesh=16).bands(q)[:,:n]
     evaluated[output]=metrics(reference,pred,ao.ef)
    row['metrics']=evaluated[output]
   rows.append(row);dump(out/'results.json',dict(rows=rows,complete=False))
  print('one-time holdout scored',m,flush=True)
 for p,h in f['files'].items():assert sha(p)==h
 dump(out/'results.json',dict(rows=rows,complete=True,point_count=1000))
 dump(out/'complete.json',dict(results_sha256=sha(out/'results.json'),freeze_sha256=sha(BASE/'freeze.json'),unique_models_scored=len(evaluated),frozen_files_unchanged=True))

def aggregate(rows,key):
 if len(rows)!=3 or any(r['failed'] for r in rows):return None
 values=[r.get(key) for r in rows]
 if any(v is None for v in values):return None
 out={}
 for name in ['all_target','Ef_pm2','outside_Ef_pm2']:
  if all(v[name] is not None for v in values):out[name]=dict(RMS_meV=float(np.mean([v[name]['RMS_meV'] for v in values])),max_meV=max(v[name]['max_meV'] for v in values))
  else:out[name]=None
 out['per_band_RMS_meV']=np.mean([v['per_band_RMS_meV'] for v in values],axis=0).tolist()
 return out

def report():
 from openpyxl import Workbook
 result=load(BASE/'holdout-evaluation/results.json');assert result['complete']
 summary={};fmt=lambda x:'NA' if x is None else f'{x:.7g}' if isinstance(x,float) else str(x)
 lines=['# Five-material log agent / random results','','All energy errors are meV. Choices were frozen before three-seed confirmation and fresh holdout scoring. No historical formal points/scores were read. One search trajectory per method/material; confirmation seeds assess initialization variability, not search-level significance.','',
 '## Fresh A/B baseline screening','','|Material|A dev RMS|B dev RMS|Chosen|A status|B status|','|---|---:|---:|---|---|---|']
 for m in MATERIALS:
  b=load(BASE/'baselines'/m/'complete.json')
  lines.append('|'+ '|'.join(fmt(x) for x in [m,loss(b['arms']['A']),loss(b['arms']['B']),b['selected'],'failed' if b['arms']['A']['failed'] else 'valid','failed' if b['arms']['B']['failed'] else 'valid'])+'|')
 lines+=['','## Frozen three-seed confirmations','','|Material|Method|Dev all|Holdout all|Holdout Ef±2|Holdout other|Holdout max|Converged / 3|','|---|---|---:|---:|---:|---:|---:|---:|']
 for m in MATERIALS:
  summary[m]={}
  for method in ['baseline','E','R']:
   rr=[r for r in result['rows'] if r['material']==m and r['method']==method]
   dev,hold=aggregate(rr,'development_metrics'),aggregate(rr,'metrics')
   summary[m][method]=dict(development=dev,holdout=hold,converged=sum(r.get('converged',False) for r in rr),failures=sum(r['failed'] for r in rr))
   val=lambda met,name,stat:None if met is None or met[name] is None else met[name][stat]
   lines.append('|'+ '|'.join(fmt(x) for x in [m,method,val(dev,'all_target','RMS_meV'),val(hold,'all_target','RMS_meV'),val(hold,'Ef_pm2','RMS_meV'),val(hold,'outside_Ef_pm2','RMS_meV'),val(hold,'all_target','max_meV'),summary[m][method]['converged']])+'|')
  for comparator in ['baseline','R']:
   e,b=summary[m]['E']['holdout'],summary[m][comparator]['holdout']
   summary[m]['E']['vs_'+comparator]=None if e is None or b is None else dict(absolute_reduction_meV=b['all_target']['RMS_meV']-e['all_target']['RMS_meV'],relative_reduction=None if b['all_target']['RMS_meV']==0 else 1-e['all_target']['RMS_meV']/b['all_target']['RMS_meV'])
 cost=load(BASE/'audit.json');lines+=['','## Costs and audit','',f"API calls: {cost['actual_API_calls']}/60; conservative charged upper bound ${cost['charged_upper_usd']:.6f} / $40. Matched billed sum ${cost['billed_matched_usd']:.6f} across {cost['billing_matched_calls']} calls; unmatched usage remains covered by the upper bound.",'',
 'Every E/R arm used 12 slots; invalid proposals and physical failures remained in the denominator. All actual API payloads were checked for exact requested model/medium, baseline identity and own-history isolation. R proposals were replayed from the frozen RNG seed. No near-Ef guard or post-hoc pass criterion was used.','',
 'See registration.json, choices.json, audit.json, freeze.json, API transcripts, per-evaluation receipt.json and holdout-evaluation/results.json for per-band diagnostics, configurations, failures, gradients, seeds and hashes.']
 dump(BASE/'summary.json',dict(materials=summary,cost=cost,source=load(BASE/'source.json')))
 (BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
 wb=Workbook();ws=wb.active;ws.title='final endpoint metrics';ws.append(['material','method','seed','failed','converged','gradient','dev RMS','holdout RMS','Ef2 RMS','other RMS','max error'])
 for r in result['rows']:
  d,h=r.get('development_metrics') or {},r.get('metrics') or {}
  ws.append([r.get(k) for k in ['material','method','seed','failed','converged','gradient']]+[(d.get('all_target') or {}).get('RMS_meV')]+[(h.get(m) or {}).get('RMS_meV') for m in ['all_target','Ef_pm2','outside_Ef_pm2']]+[(h.get('all_target') or {}).get('max_meV')])
 ws=wb.create_sheet('search attempts');ws.append(['material','arm','index','failed','dev RMS','converged','Omega log','gradient','proposal','reason','failure'])
 for m in MATERIALS:
  for arm in ['E','R']:
   for e in load(BASE/'search'/m/arm/'complete.json')['events']:
    r=e['receipt'];ws.append([m,arm,e['index'],r['failed'],loss(r),r.get('converged'),r.get('Omega_log'),r.get('gradient'),json.dumps(e['proposal']),e['explanation'].get('reason'),json.dumps(r.get('failure'))])
 for ws in wb:
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=22
 wb.save(BASE/'results.xlsx')
 dump(BASE/'complete.json',dict(summary_sha256=sha(BASE/'summary.json'),results_sha256=sha(BASE/'holdout-evaluation/results.json'),source_commit=load(BASE/'source.json')['commit'],api_upper_usd=cost['charged_upper_usd']))

if __name__=='__main__':
 if sys.argv[1]=='all':freeze();blind();report()
 else:globals()[sys.argv[1]]()
