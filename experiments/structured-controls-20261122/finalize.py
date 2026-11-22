"""Audit fixed proposals and seed receipts before one reused-test evaluation batch."""
from common import *
from prepare import candidates,SEVEN

def mean_metric(rows,key,name='all_target'):
 if len(rows)!=3 or any(r['failed'] or not r.get(key) or r[key].get(name) is None for r in rows):return None
 return float(np.mean([r[key][name]['RMS_meV'] for r in rows]))
def fmt(x):return 'NA' if x is None else f'{x:.6g}' if isinstance(x,(int,float)) else str(x)

def audit_freeze():
 assert not (BASE/'freeze.json').exists()
 reg=load(HERE/'registration.json');assert sha(HERE/'README.md')==reg['protocol_sha256']
 for n,h in reg['solver_file_sha256'].items():assert sha(ROOT/n)==h
 assert sha(reg['old_development_file'])==reg['old_development_sha256']
 cases=[];files={}
 for i,m in enumerate(MATERIALS):
  r=verify_inputs(m)
  assert sha(BASE/'metadata'/m/'spectra.npz')==r['reference_sha256']
  with np.load(BASE/'metadata'/m/'spectra.npz') as d:assert candidates(r,r['baseline']['config'],d['training_full'],i)==r['candidates']
  choices=load(BASE/'choices'/f'{m}.json');assert choices['registration_sha256']==sha(HERE/'registration.json')
  confirmed=load(BASE/'confirm'/m/'complete.json');assert confirmed['choices_sha256']==sha(BASE/'choices'/f'{m}.json')
  for arm in ['G','J']:
   search=load(BASE/'search'/m/arm/'complete.json');assert search['attempts']==12 and len(search['events'])==12
   b=r['baseline'];winner=dict(index=-1,config=b['config'],loss=loss(b['arms'][b['selected']]),origin='baseline-'+b['selected'])
   for j,e in enumerate(search['events']):
    assert e['index']==j and e['proposal']==r['candidates'][arm][j] and e['receipt']['seed']==SEARCH_SEED
    if not e['receipt']['failed']:assert e['receipt']['config']==dict(e['proposal']['config'],mlwf_initial_global_seed=SEARCH_SEED)
    v=loss(e['receipt'])
    if v is not None and v<winner['loss']:winner=dict(index=j,config=e['proposal']['config'],loss=v,origin=arm)
   assert winner==search['winner']==choices['winners'][arm]
   x=confirmed['methods'][arm];assert x['config']==winner['config']
   assert [v['seed'] for v in x['receipts']]==CONFIRM_SEEDS
   for v in x['receipts']:
    assert v['config']==dict(x['config'],mlwf_initial_global_seed=v['seed'])
    cases.append(dict(material=m,method=arm,seed=v['seed'],failed=v['failed'],converged=v['converged'],development_metrics=v.get('metrics'),output=v['output'],config=x['config'],reused_from=x['reused_from']))
    for p in Path(v['output']).rglob('*'):
     if p.is_file() and p.suffix in ['.json','.h5']:files[str(p)]=sha(p)
 for m in SEVEN:
  r=reg['seven'][m];p=Path(r['folder']);assert len(load(p/'complete.json')['rows'])==3
  for name,h in r['wrapper_sha256'].items():assert sha(p/name)==h
  for f,h in {**r['old_endpoint_hashes'],**r['solver_hashes']}.items():assert sha(f)==h
 for folder in ['search','choices','confirm','seven','metadata']:
  for p in (BASE/folder).rglob('*'):
   if p.is_file() and p.suffix in ['.json','.h5','.npz']:files[str(p)]=sha(p)
 for p in [HERE/'README.md',HERE/'registration.json',BASE/'source.json']:files[str(p)]=sha(p)
 dump(BASE/'audit.json',dict(passed=True,search_attempts=120,confirmations=30,seven_endpoints=21,proposals_replayed=True,source_hashes_verified=True,reused_test_set=True,paid_API_calls=0))
 dump(BASE/'freeze.json',dict(files=files,cases=cases,audit_sha256=sha(BASE/'audit.json')))

def score():
 out=BASE/'holdout-evaluation';out.mkdir(exist_ok=False)
 f=load(BASE/'freeze.json');reg=load(HERE/'registration.json')
 for p,h in f['files'].items():assert sha(p)==h
 assert sha(reg['prior_blind_file'])==reg['prior_blind_sha256']
 dump(out/'opened.json',dict(single_supplementary_batch=True,reused_test_set=True,freeze_sha256=sha(BASE/'freeze.json'),coordinates_sha256=reg['prior_blind_sha256']))
 q=np.array(load(reg['prior_blind_file']));assert q.shape==(1000,3)
 prior=load(Path(reg['prior_root'])/'holdout-evaluation/results.json');assert prior['complete']
 cached={x['output']:x['metrics'] for x in prior['rows'] if not x['failed']}
 rows=[]
 for m in MATERIALS:
  r=verify_inputs(m);cfg=r['config'];ao=AO(r['inputs']);o,n=cfg['common_target_offset'],cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n]
  for case in f['cases']:
   if case['material']!=m:continue
   row=dict(case)
   if not row['failed']:
    p=row['output']
    if p not in cached:cached[p]=metrics(ref,Model(Path(p)/'model',mesh=16).bands(q)[:,:n],ao.ef)
    row['metrics']=cached[p]
   rows.append(row);dump(out/'results.json',dict(rows=rows,complete=False))
 for p,h in f['files'].items():assert sha(p)==h
 dump(out/'results.json',dict(rows=rows,complete=True,point_count=1000))
 dump(out/'complete.json',dict(results_sha256=sha(out/'results.json'),freeze_sha256=sha(BASE/'freeze.json'),frozen_files_unchanged=True))

def report():
 reg=load(HERE/'registration.json');priorroot=Path(reg['prior_root']);assert sha(priorroot/'summary.json')==reg['prior_summary_sha256'];prior=load(priorroot/'summary.json')['materials']
 rows=load(BASE/'holdout-evaluation/results.json')['rows'];summary={}
 lines=['# Structured supplementary controls','','Post-hoc extension after prior holdout disclosure. Same 1000-point test set reused; development-only selection. RMS values are arithmetic means over three seeds; meV. One search trajectory per arm/material.','','|Material|Method|Dev RMS|Test RMS|Test Ef±2|Test max|Converged / 3|Failed / 3|','|---|---|---:|---:|---:|---:|---:|---:|']
 for m in MATERIALS:
  summary[m]={}
  for method in ['baseline','E','R','G','J']:
   if method in ['G','J']:
    rr=[x for x in rows if x['material']==m and x['method']==method]
    v=dict(dev_RMS=mean_metric(rr,'development_metrics'),test_RMS=mean_metric(rr,'metrics'),test_Ef2=mean_metric(rr,'metrics','Ef_pm2'),test_max=max((x['metrics']['all_target']['max_meV'] for x in rr if not x['failed']),default=None),converged=sum(x['converged'] for x in rr),failed=sum(x['failed'] for x in rr))
   else:
    p=prior[m][method];d,h=p['development'],p['holdout']
    v=dict(dev_RMS=d['all_target']['RMS_meV'] if d else None,test_RMS=h['all_target']['RMS_meV'] if h else None,test_Ef2=(h.get('Ef_pm2') or {}).get('RMS_meV') if h else None,test_max=h['all_target']['max_meV'] if h else None,converged=p['converged'],failed=p['failures'])
   summary[m][method]=v;lines.append('|'+ '|'.join(map(fmt,[m,method,*v.values()]))+'|')
 lines+=['','## Seven A lower-window checks (development only)','','Same original solver and seed pairing, only frozen lower bound changed. Delta = new minus old.','','|Material|Old A RMS|New A RMS|Delta|Old Ef±2|New Ef±2|New converged / 3|New failed / 3|','|---|---:|---:|---:|---:|---:|---:|---:|']
 seven={}
 for m in SEVEN:
  rr=load(BASE/'seven'/m/'complete.json')['rows'];old=[x['old'] for x in rr];a=mean_metric(old,'metrics');b=mean_metric(rr,'metrics');v=dict(old_RMS=a,new_RMS=b,delta=None if a is None or b is None else b-a,old_Ef2=mean_metric(old,'metrics','Ef_pm2'),new_Ef2=mean_metric(rr,'metrics','Ef_pm2'),converged=sum(x['converged'] for x in rr),failed=sum(x['failed'] for x in rr));seven[m]=v
  lines.append('|'+ '|'.join(map(fmt,[m,*v.values()]))+'|')
 lines+=['','G = simple grid; J = local random. Baseline/E/R are saved preceding-campaign results, not reruns.','All attempts, failures, shell toggles, seed metrics and convergence are preserved in JSON and Excel.','No new model API requests. No historical formal coordinates read.']
 (BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n');dump(BASE/'summary.json',dict(materials=summary,seven=seven,post_hoc_reused_test=True))
 from openpyxl import Workbook
 wb=Workbook();ws=wb.active;ws.title='comparisons';ws.append(['material','method','dev RMS','test RMS','test Ef2','test max','converged','failed'])
 for m,v in summary.items():
  for method,z in v.items():ws.append([m,method,*z.values()])
 ws=wb.create_sheet('test seed results');ws.append(['material','method','seed','failed','converged','dev RMS','test RMS'])
 for x in rows:ws.append([x['material'],x['method'],x['seed'],x['failed'],x['converged'],(x.get('development_metrics') or {}).get('all_target',{}).get('RMS_meV'),(x.get('metrics') or {}).get('all_target',{}).get('RMS_meV')])
 ws=wb.create_sheet('search');ws.append(['material','arm','index','failed','RMS','config','structural error'])
 for m in MATERIALS:
  for arm in ['G','J']:
   for e in load(BASE/'search'/m/arm/'complete.json')['events']:ws.append([m,arm,e['index'],e['receipt']['failed'],loss(e['receipt']),json.dumps(e['proposal']['config']),e['proposal']['error']])
 ws=wb.create_sheet('seven paired seeds');ws.append(['material','seed','old failed','new failed','old RMS','new RMS','delta','new converged'])
 for m in SEVEN:
  for x in load(BASE/'seven'/m/'complete.json')['rows']:ws.append([m,x['seed'],x['old']['failed'],x['failed'],(x['old'].get('metrics') or {}).get('all_target',{}).get('RMS_meV'),(x.get('metrics') or {}).get('all_target',{}).get('RMS_meV'),x['delta_RMS_meV'],x['converged']])
 wb.save(BASE/'results.xlsx');dump(BASE/'complete.json',dict(summary_sha256=sha(BASE/'summary.json'),test_results_sha256=sha(BASE/'holdout-evaluation/results.json'),audit_passed=True,source=load(BASE/'source.json')))

if __name__=='__main__':
 audit_freeze();score();report()
