"""Six candidates per B/E, each scored after three full MLWF runs."""
from common import *
from space import limits,proposal_from_config,validate,decode,encode
from llm_broker import request
from llm_api import BudgetStop
import concurrent.futures

def aggregate(receipts):
 vals=[float('inf') if x['failed'] else x['metrics']['all_target']['RMS_meV'] for x in receipts]
 near=[float('inf') if x['failed'] else x['metrics']['Ef_pm2']['RMS_meV'] for x in receipts]
 return dict(all_target_RMS_meV=None if not np.isfinite(np.median(vals)) else float(np.median(vals)),near_RMS_meV=None if not np.isfinite(np.median(near)) else float(np.median(near)),failed_slots=sum(x['failed'] for x in receipts),converged=sum(x.get('converged',False) for x in receipts))

def evaluate_candidate(m,cfg,out):
 out.mkdir(parents=True,exist_ok=False)
 if cfg is None:
  receipts=[]
  for i in INIT:
   d=out/f'init-{i}';d.mkdir();r=dict(seed=i,failed=True,seconds=0.,charged_science_seconds=600.,failure=dict(kind='proposal_validation',message='Invalid proposed configuration'),reason='Invalid proposed configuration');dump(d/'receipt.json',r);receipts.append(r)
 else:
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(lambda i:long_run(m,cfg,out/f'init-{i}',i),INIT))
 return receipts,aggregate(receipts)

def timing_observation(r):
 t=r.get('timing')
 if not t:return dict(seed=r['seed'],process_seconds=r.get('process_seconds'),available=False)
 return dict(seed=r['seed'],process_seconds=r.get('process_seconds'),status=t['status'],current_phase=t['current_phase'],compile_seconds_inclusive=round(t['compile_seconds_inclusive'],3),phase_wall_seconds={p['name']:round(p['wall_seconds'],3) for p in t['phases']})

def observation(event,reg,ready):
 good=[r for r in event['receipts'] if not r['failed']];n=reg['config']['common_target_count'];diag=[]
 for r in good:
  p=Path(r['output'])/'disentangle-report.json';x=json.loads(p.read_text());f=x['scdm'].get('frozen',[])
  diag.append(dict(seed=r['seed'],gradient=r['gradient'],converged=r['converged'],metrics=r['metrics'],Omega=x['Omega'],Omega_initial=x['Omega_initial'],iterations=x['MLWF_iterations_actual'],seconds=x['MLWF_seconds'],stop=x['MLWF_stop_reason'],frozen_counts=[v['frozen_count'] for v in f],gauge_min=min((v['gauge_min_singular'] for v in f),default=None),near_Ef_training_projection_min=x['near_Ef_training_projection_min']))
 return dict(summary=event['aggregate'],initializations=diag,error=event['error'],failures=[dict(seed=r['seed'],**r.get('failure',dict(kind='unknown',message=r.get('error','No structured failure')))) for r in event['receipts'] if r['failed']],timings=[timing_observation(r) for r in event['receipts']],per_band_RMS_median=None if not good else np.median([r['metrics']['per_band_RMS_meV'] for r in good],axis=0).tolist())

def run(m,seed,resume=False,only_arm=None):
 out=BASE/'runs'/m/str(seed);t=time.monotonic();reg=registration(m)
 if resume or only_arm or (out/'shared.json').exists():
  ready=json.loads((out/'shared.json').read_text())['ready']
 else:
  out.mkdir(parents=True,exist_ok=False);server=Server(m,out/'metadata');ready=server.ready;server.close()
 space=limits(m,ready);b=short_config(reg['config'],10000000,600);b['scdm_weight_mix']=.5
 if not resume and not only_arm and not (out/'shared.json').exists():dump(out/'shared.json',dict(ready=ready,space=space,seconds=time.monotonic()-t,summary_sha256=sha(HERE/'SUMMARY.md'),registration_sha256=sha(HERE/'configs/registration.json')))
 for arm in ([only_arm] if only_arm else ARMS):
  if resume and arm=='B':continue
  d=out/arm
  if not resume:d.mkdir(exist_ok=bool(only_arm))
  events=[];winner=None;guard=None;charged=0.;start=time.monotonic();api_seconds=0.;rng=np.random.default_rng(seed);stop=None
  if resume:
   checkpoint=json.loads((d/'resume-checkpoint.json').read_text());events=checkpoint['events'];charged=checkpoint['charged_seconds'];api_seconds=checkpoint['api_seconds'];guard=checkpoint['near_guard'];winner=checkpoint['winner']
  for index in range(len(events),6):
   if charged+3*600>10800:raise RuntimeError('Insufficient registered budget: refuse silent extra/partial candidate')
   candidate_start=time.monotonic();api_before=api_seconds
   cfg=None;error=None;meta={};reason='Common baseline';proposal=None
   try:
    if index==0:cfg=dict(b)
    elif arm=='B':
     vector=rng.uniform(0,1,len(encode(b,space)));proposal=dict(normalized_vector=vector.tolist());cfg=decode(vector,b,space,10000000,600);reason='Seeded independent normalized mixed-space uniform sample; illegal proposals not repaired'
    else:
     history=[]
     for e in events:
      history.append(dict(index=e['index'],config=None if e['config'] is None else proposal_from_config(e['config'],space),proposed=e.get('proposal'),reason=e['reason'],diagnosis=e.get('diagnosis'),hypothesis=e.get('hypothesis'),qualified=e['qualified'],observation=e['observation']))
     payload=dict(material=m,search_seed=seed,split='development',physical_Ef=b['fermi_level'],legal_space=space,near_Ef_guard_meV=guard,history=history,remaining_candidates=6-index,remaining_science_seconds=10800-charged,shell_projection={k:[sum(row[i-1] for i in ids) for row in ready['projection']] for k,ids in space['shells'].items()},semicore_projection=ready.get('semicore_projection'),semicore_energy_min=ready.get('semicore_energy_min'),semicore_energy_max=ready.get('semicore_energy_max'))
     assert set(payload)=={'material','search_seed','split','physical_Ef','legal_space','near_Ef_guard_meV','history','remaining_candidates','remaining_science_seconds','shell_projection','semicore_projection','semicore_energy_min','semicore_energy_max'}
     dump(d/f'observation-{index}.json',payload);at=time.monotonic()
     try:answer=request([dict(role='system',content=(HERE/'prompt.txt').read_text()),dict(role='user',content=json.dumps(payload))],f'fair20261120/{m}/{seed}/E/{index}')
     finally:api_seconds+=time.monotonic()-at
     meta=json.loads(answer)
     if not isinstance(meta,dict) or set(meta)!={'diagnosis','hypothesis','reason','config'}:raise ValueError('Return exactly diagnosis/hypothesis/reason/config')
     if any(not isinstance(meta[k],str) or not meta[k].strip() for k in ['diagnosis','hypothesis','reason']):raise ValueError('Scientific explanations required')
     proposal=meta['config'];reason=meta['reason'];cfg=validate(proposal,b,space,10000000,600)
   except BudgetStop as ex:
    dump(out/'STOP.json',dict(reason=str(ex)));return
   except (RuntimeError,OSError,TimeoutError) as ex:
    dump(out/'STOP.json',dict(reason=str(ex),index=index,arm=arm,infrastructure=True));raise
   except Exception as ex:error=str(ex)
   at=time.monotonic();receipts,agg=evaluate_candidate(m,cfg,d/f'candidate-{index}')
   # Sum independent process walls, not parallel elapsed; local overhead additional.
   local=max(0.,time.monotonic()-candidate_start-(api_seconds-api_before)-max((r['seconds'] for r in receipts),default=0.));cost=3*600.;charged+=cost
   if index==0 and agg['near_RMS_meV'] is not None:guard=max(1.2*agg['near_RMS_meV'],agg['near_RMS_meV']+.2)
   qualified=agg['all_target_RMS_meV'] is not None and agg['near_RMS_meV'] is not None and (index==0 or (guard is not None and agg['near_RMS_meV']<=guard))
   event=dict(index=index,config=cfg,proposal=proposal,reason=reason,diagnosis=meta.get('diagnosis'),hypothesis=meta.get('hypothesis'),error=error,receipts=receipts,aggregate=agg,qualified=qualified,seconds_charged=cost,process_seconds=sum(r.get('process_seconds',r['seconds']) for r in receipts),diagnostic_overhead_seconds=local,invalid=error is not None or any(r['failed'] for r in receipts))
   event['observation']=observation(event,reg,ready);events.append(event)
   if qualified and (winner is None or agg['all_target_RMS_meV']<winner['aggregate']['all_target_RMS_meV']):winner=event
   dump(d/'search-progress.json',dict(events=events,charged_seconds=charged,api_seconds=api_seconds))
  dump(d/'complete.json',dict(material=m,arm=arm,search_seed=seed,winner=winner,events=events,near_guard=guard,charged_seconds=charged,budget=10800,budget_exceeded=charged>10800,attempts=len(events),failures=sum(e['invalid'] for e in events),api_seconds=api_seconds,elapsed_seconds=time.monotonic()-start,process_seconds=sum(e['process_seconds'] for e in events),diagnostic_overhead_seconds=sum(e['diagnostic_overhead_seconds'] for e in events)))
 
 if all((out/a/'complete.json').exists() for a in ARMS):dump(out/'complete.json',dict(material=m,seed=seed,arms=ARMS))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--resume' in sys.argv,'E' if '--only-E' in sys.argv else ('B' if '--only-B' in sys.argv else None))
