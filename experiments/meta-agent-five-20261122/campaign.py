"""Fresh A/B baselines, twelve one-seed searches, then frozen confirmations."""
from common import *
from space import validate,sample
from concurrent.futures import ThreadPoolExecutor

def evaluate(m,cfg,path,seed):
 server=None
 try:
  server=Server(m,path.name)
  return run_evaluation(m,cfg,path,seed,server)
 finally:
  if server:server.close()

def baselines(m):
 r=verify_inputs(m);out=BASE/'baselines'/m;out.mkdir(parents=True,exist_ok=False)
 def one(a):return a,evaluate(m,r['configs'][a],out/a,SEARCH_SEED)
 with ThreadPoolExecutor(max_workers=2) as pool:arms=dict(pool.map(one,['A','B']))
 valid=[a for a in ['A','B'] if not arms[a]['failed']]
 chosen=min(valid,key=lambda a:(loss(arms[a]),a)) if valid else None
 dump(out/'complete.json',dict(material=m,arms=arms,selected=chosen,
  status='comparable' if len(valid)==2 else 'availability fallback' if valid else 'both failed',
  config=None if chosen is None else r['configs'][chosen]))
 print('BASELINE',m,chosen,{a:loss(v) for a,v in arms.items()},flush=True)

def search(m,arm):
 from llm_broker import request
 from llm_api import BudgetStop
 r=verify_inputs(m);baseline=load(BASE/'baselines'/m/'complete.json')
 out=BASE/'search'/m/arm;out.mkdir(parents=True,exist_ok=False)
 rng=np.random.default_rng(2026112200+MATERIALS.index(m))
 events=[];winner=None
 if baseline['selected']:
  a=baseline['selected'];winner=dict(index=-1,config=baseline['config'],loss=loss(baseline['arms'][a]),origin='baseline-'+a)
 server=None
 try:
  server=Server(m,arm)
  preparation=server.preparation_seconds
  for i in range(12):
   proposal_value=None;cfg=None;explanation={};error=None;draws=None
   if arm=='E':
    history=[dict(index=e['index'],proposal=e['proposal'],diagnosis=e['explanation'].get('diagnosis'),hypothesis=e['explanation'].get('hypothesis'),reason=e['explanation'].get('reason'),observation=observation(e['receipt'])) for e in events]
    payload=dict(material=m,objective='development all-target RMS meV',initialization_seed=SEARCH_SEED,
     legal_space=r['space'],physical_Ef=r['physical_Ef'],L=r['L'],U=r['U'],
     shell_projection=r['shell_projection'],baselines={a:dict(config=proposal(r['configs'][a],r),observation=observation(v)) for a,v in baseline['arms'].items()},
     baseline_selected=baseline['selected'],history=history,remaining_evaluations=12-i)
    dump(out/f'payload-{i:02d}.json',payload)
    try:
     text=request([dict(role='system',content=(HERE/'prompt.txt').read_text()),dict(role='user',content=json.dumps(payload))],f'five20261122/{m}/E/{i}')
     explanation=json.loads(text)
     if not isinstance(explanation,dict) or set(explanation)!={'diagnosis','hypothesis','reason','config'}:raise ValueError('Return exactly diagnosis/hypothesis/reason/config')
     if any(type(explanation[k]) is not str or not explanation[k].strip() for k in ['diagnosis','hypothesis','reason']):raise ValueError('Explanations must be nonempty strings')
     proposal_value=explanation['config'];cfg=validate(proposal_value,r)
    except BudgetStop:
     dump(out/'STOP.json',dict(reason='API budget stop',index=i));raise
    except Exception as e:
     error=str(e)[:1600]
     if not isinstance(explanation,dict):explanation={}
   else:
    proposal_value,draws=sample(r,rng);cfg=validate(proposal_value,r)
   path=out/f'candidate-{i:02d}'
   if cfg is None:
    path.mkdir();receipt=dict(material=m,seed=SEARCH_SEED,failed=True,converged=False,seconds=0.,charged_science_seconds=600.,failure=dict(kind='proposal_or_API_error',message=error))
    dump(path/'receipt.json',receipt)
   else:
    if server.process.poll() is not None:
     server.close();server=Server(m,arm+'-restart-'+str(i))
    receipt=run_evaluation(m,cfg,path,SEARCH_SEED,server)
   event=dict(index=i,proposal=proposal_value,config=cfg,explanation={k:explanation[k] for k in ['diagnosis','hypothesis','reason'] if k in explanation},error=error,receipt=receipt,structural_random_draws=draws)
   events.append(event)
   if loss(receipt) is not None and (winner is None or loss(receipt)<winner['loss']):winner=dict(index=i,config=cfg,loss=loss(receipt),origin=arm)
   dump(out/'progress.json',dict(events=events,winner=winner,charged_science_seconds=600*len(events)))
   print(m,arm,i,'FAILED' if receipt['failed'] else loss(receipt),flush=True)
  dump(out/'complete.json',dict(material=m,arm=arm,events=events,winner=winner,attempts=12,charged_science_seconds=7200,shared_preparation_seconds=preparation))
 finally:
  if server:server.close()

def freeze_choices():
 assert not (BASE/'choices.json').exists()
 choices={};files={}
 for m in MATERIALS:
  b=load(BASE/'baselines'/m/'complete.json');methods=dict(baseline=b['config'])
  for arm in ['E','R']:
   p=BASE/'search'/m/arm/'complete.json';x=load(p)
   assert x['attempts']==12 and len(x['events'])==12 and x['charged_science_seconds']==7200
   valid=[(e['index'],e['config'],loss(e['receipt'])) for e in x['events'] if loss(e['receipt']) is not None]
   if b['selected']:valid.insert(0,(-1,b['config'],loss(b['arms'][b['selected']])))
   if valid:
    best=min(valid,key=lambda t:(t[2],t[0]));assert x['winner']['index']==best[0] and x['winner']['config']==best[1]
   else:assert x['winner'] is None
   methods[arm]=None if x['winner'] is None else x['winner']['config']
  choices[m]=dict(baseline_selected=b['selected'],methods=methods)
 for folder in ['baselines','search']:
  for p in (BASE/folder).rglob('*'):
   if p.is_file() and p.suffix in ['.json','.h5']:files[str(p)]=sha(p)
 dump(BASE/'choices.json',dict(materials=choices,confirmation_seeds=CONFIRM_SEEDS,files=files,source_registration_sha256=sha(HERE/'registration.json')))

def confirm(m):
 choices=load(BASE/'choices.json');cfgs=choices['materials'][m]['methods'];out=BASE/'confirm'/m;out.mkdir(parents=True,exist_ok=False)
 refs={};computed={}
 for method,cfg in cfgs.items():
  if cfg is None:
   refs[method]=dict(failed_selection=True,receipts=[]);continue
  key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
  if key not in computed:
   def one(seed):return evaluate(m,cfg,out/key/f'seed-{seed}',seed)
   with ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(one,CONFIRM_SEEDS))
   computed[key]=dict(config=cfg,receipts=receipts,config_identity_sha256=key)
  refs[method]=dict(computed[key],reused_from=next((k for k,v in refs.items() if v.get('config_identity_sha256')==key),None))
 dump(out/'complete.json',dict(material=m,methods=refs,choices_sha256=sha(BASE/'choices.json')))

if __name__=='__main__':
 if sys.argv[1]=='baselines':baselines(sys.argv[2])
 elif sys.argv[1]=='search':search(sys.argv[2],sys.argv[3])
 elif sys.argv[1]=='freeze':freeze_choices()
 elif sys.argv[1]=='confirm':confirm(sys.argv[2])
