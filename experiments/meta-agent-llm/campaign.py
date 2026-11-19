"""Paired finite A/A+/B/D/E campaign. No blind inputs or adaptive metrics."""
import concurrent.futures,json,time
from common import *
from space import limits,validate,decode,encode,proposal_from_config,within_legacy_D
from rule_policy import RuleAgent
from llm_api import BudgetStop
from llm_broker import request as call

def diagnosis(server,event,space):
 n=space['common_target_count'];r=event.get('report') or {};scdm=r.get('scdm',{});frozen=scdm.get('frozen') or []
 return dict(split='development',per_band_RMS_meV=None if not event.get('metrics') else event['metrics']['per_band_RMS_meV'],shell_projection={k:[sum(row[i-1] for i in ids) for row in server.ready['projection']] for k,ids in space['shells'].items()},metrics=event.get('metrics'),short_MLWF={k:r.get(k) for k in ['MLWF_iterations_actual','MLWF_seconds','MLWF_projected_gradient_inf','MLWF_converged','MLWF_stop_reason','Omega','Omega_initial','near_Ef_training_projection_min']},semicore_bands=[dict(band=i+1,energy_range_eV=[server.ready['semicore_energy_min'][i],server.ready['semicore_energy_max'][i]],shell_projection={k:round(sum(row[j-1] for j in ids),8) for k,ids in space['shells'].items()}) for i,row in enumerate(server.ready.get('semicore_projection',[]))],frozen_counts=[x['frozen_count'] for x in frozen],gauge_min=min((x['gauge_min_singular'] for x in frozen),default=None),failure=event.get('error'),training_target_energy_bounds=[server.ready['L'],server.ready['U']])
def brief(e,space):
 return dict(index=e['index'],config=proposal_from_config(e['config'],space) if e.get('config') else e.get('proposed_config'),metrics=e.get('metrics'),qualified=e['qualified'],error=e.get('error'),reason=e.get('reason'),diagnosis=e.get('diagnosis'),hypothesis=e.get('hypothesis'),short_MLWF={k:e.get('report',{}).get(k) for k in ['MLWF_iterations_actual','MLWF_projected_gradient_inf','MLWF_converged','MLWF_stop_reason']})
def run(m,seed):
 protocol=json.loads((HERE/'configs/protocol.json').read_text());steps=protocol['short_steps'];seconds=protocol['short_seconds'];out=BASE/'runs'/m/str(seed);out.mkdir(parents=True,exist_ok=False)
 t=time.monotonic();reg,q,ref=development(m);server=Server(m,out);shared=time.monotonic()-t;space=limits(m,server.ready);b=short_config(reg['config'],steps,seconds);b['scdm_weight_mix']=.5
 dump(out/'shared.json',dict(ready=server.ready,space=space,seconds=shared,summary_sha256=sha(HERE/'SUMMARY.md'),registration_sha256=sha(HERE/'configs/registration.json')))
 guard=None;selections={};global_stop=None
 for arm in ARMS:
  dest=out/arm;dest.mkdir();start=time.monotonic();science=0.;api_seconds=0.;events=[];winner=None;stagehistory=[];obs=None;stagebest=None;rng=np.random.default_rng(seed);population=[];losses=[]
  oldtheta=np.array([b['scdm_mu'],b['scdm_sigma'],-2.,2.]);L=server.ready['L'];U=server.ready['U'];W=U-L
  lower=np.minimum([U-.1*W,.05*W,-4.,.5],oldtheta);upper=np.maximum([U+.1*W,.2*W,-.5,4.],oldtheta)
  actions=reg['actions'];action=actions[0];rule=RuleAgent();n0=b['common_target_count'];last_error=None
  count=1 if arm=='A' else 13 if arm=='A+' else 24
  for index in range(count):
   science=time.monotonic()-start-api_seconds
   if science>=1250 or global_stop:break
   cfg=None;reason='';meta={};err=None;vector=None
   try:
    if arm=='A':cfg=dict(b);reason='Registered fixed baseline'
    elif arm=='A+':cfg=dict(b,num_wann=n0+index);reason='Fixed continuous parameters and full AO pool; enumerate 0..12 extra dimensions'
    elif arm=='B':
     if index==0:vector=encode(b,space)
     elif index<4:vector=rng.uniform(0,1,len(encode(b,space)))
     else:
      target=index%4;a,c,d=rng.permutation([i for i in range(4) if i!=target]);mut=np.clip(population[a]+.8*(population[c]-population[d]),0,1);cross=rng.random(len(mut))<.7;cross[rng.integers(len(mut))]=True;vector=np.where(cross,mut,population[target])
     reason='Mixed-variable DE rand/1/bin F=.8 CR=.7 population=4; no repair of illegal decoded points';cfg=decode(vector,b,space,steps,seconds)
    elif arm=='D':
     stage=index//8;e=index%8
     if e==0:
      robs=dict(split='development',projection=server.ready['projection'],per_band_error2=[1.]*n0 if obs is None or obs['per_band_RMS_meV'] is None else [x*x for x in obs['per_band_RMS_meV']],capacity_failure=bool(last_error and 'Frozen count' in last_error),rank_failure=bool(last_error and 'rank' in last_error),gauge_min=None if obs is None else obs['gauge_min'])
      p=rule.propose(robs,actions,stagehistory,dict(evaluations=24-index,seconds=1250-science));stagebest=None;action=next(a for a in actions if a['id']==p.action_id);stagehistory.append(dict(action_id=p.action_id,reason=p.reason));population=[];losses=[]
      dump(dest/f'proposal-{stage}.json',dict(observation=robs,proposal=p.__dict__,action=action))
     if e==0:vector=oldtheta.copy()
     elif e<4:vector=rng.uniform(lower,upper)
     else:
      target=e%4;a,c,d=rng.permutation([i for i in range(4) if i!=target]);mut=np.clip(population[a]+.8*(population[c]-population[d]),lower,upper);cross=rng.random(4)<.7;cross[rng.integers(4)]=True;vector=np.where(cross,mut,population[target])
     cfg=dict(b,num_wann=action['num_wann'],scdm_column_pool=action['pool'],target_orbitals=action['pool'],scdm_mu=float(vector[0]),scdm_sigma=float(vector[1]),scdm_frozen_bounds=vector[2:].tolist());reason=stagehistory[-1]['reason']
    elif index==0:cfg=dict(b);reason='Common baseline diagnostic; counts as candidate 1'
    else:
     payload=dict(material=m,search_seed=seed,physical_Ef=b['fermi_level'],legal_space=space,observation=obs,history=[brief(e,space) for e in events],near_Ef_guard_meV=guard,remaining_budget=dict(candidate_attempts=24-index,solver_seconds=1250-science),validation_error=last_error)
     dump(dest/f'observation-{index:02d}.json',payload);at=time.monotonic()
     try:answer=call([dict(role='system',content=(HERE/'prompt.txt').read_text()),dict(role='user',content=json.dumps(payload))],f'{m}/{seed}/E/{index}')
     finally:api_seconds+=time.monotonic()-at
     try:meta=json.loads(answer)
     except json.JSONDecodeError:raise ValueError('Reply must be one JSON object, without Markdown')
     if not isinstance(meta,dict) or set(meta)!={'diagnosis','hypothesis','reason','config'}:raise ValueError('Reply fields must be diagnosis,hypothesis,reason,config')
     if any(not isinstance(meta[k],str) or not meta[k].strip() for k in ['diagnosis','hypothesis','reason']):raise ValueError('Nonempty scientific explanations required')
     reason=meta['reason'];cfg=validate(meta['config'],b,space,steps,seconds)
   except BudgetStop as ex:
    global_stop=str(ex);dump(BASE/'API-STOP.json',dict(reason=global_stop,material=m,seed=seed));break
   except Exception as ex:err=str(ex)
   report={};met=None;elapsed=0.
   if cfg is not None and err is None:
    at=time.monotonic()
    try:
     remaining=1250-science
     if remaining<seconds+3:break
     result=server.invoke(cfg,dest/f'candidate-{index:02d}',remaining)
     if not result['success']:raise ValueError(result['error'])
     report=result['report'];endpoint(report);met=evaluate(dest/f'candidate-{index:02d}',q,ref,cfg)
    except Exception as ex:err=str(ex)
    elapsed=time.monotonic()-at;science+=elapsed
   # Failed legal validation consumes one candidate, with its full error sent back.
   qualified=met is not None and (arm=='A' or (guard is not None and met['Ef_pm2']['RMS_meV']<=guard));loss=met['all_target']['RMS_meV'] if qualified else float('inf')
   event=dict(index=index,config=cfg,proposed_config=meta.get('config'),reason=reason,diagnosis=meta.get('diagnosis'),hypothesis=meta.get('hypothesis'),report=report,metrics=met,qualified=qualified,success=met is not None,error=err,seconds=elapsed,output=str(dest/f'candidate-{index:02d}'))
   event['within_legacy_D_space']=False if cfg is None else within_legacy_D(cfg,reg,server.ready)
   events.append(event);last_error=err;science=time.monotonic()-start-api_seconds
   if met is not None:
    if arm=='D':
     if stagebest is None or met['all_target']['RMS_meV']<stagebest['metrics']['all_target']['RMS_meV']:stagebest=event;obs=diagnosis(server,event,space)
    elif obs is None or met['all_target']['RMS_meV']<=min((e['metrics']['all_target']['RMS_meV'] for e in events[:-1] if e.get('metrics')),default=float('inf')):obs=diagnosis(server,event,space)
   if obs is None:obs=diagnosis(server,event,space)
   # Always expose most recent failure and diagnostic, even if incumbent is better.
   obs['last_candidate']=diagnosis(server,event,space)
   if qualified and (winner is None or loss<winner['metrics']['all_target']['RMS_meV']):winner=event
   if arm in ['B','D'] and vector is not None:
    e=index if arm=='B' else index%8
    if e<4:population.append(vector);losses.append(loss)
    elif loss<=losses[e%4]:population[e%4]=vector;losses[e%4]=loss
   dump(dest/'search-progress.json',dict(events=events,search_seconds=science,api_seconds=api_seconds,attempts=len(events)))
   if server.p.poll() is not None:
    server.close();at=time.monotonic();server=Server(m,out/f'restarted-{arm}-{index}');science+=time.monotonic()-at
  if arm=='A' and winner:guard=max(1.2*winner['metrics']['Ef_pm2']['RMS_meV'],winner['metrics']['Ef_pm2']['RMS_meV']+.2)
  science=time.monotonic()-start-api_seconds
  record=dict(material=m,arm=arm,search_seed=seed,winner=winner,near_guard=None if arm=='A' else guard,search_seconds=science,api_seconds=api_seconds,elapsed_seconds=time.monotonic()-start,attempts=len(events),failures=sum(not e['success'] for e in events),guard_rejections=sum(e['success'] and not e['qualified'] for e in events),stop_reason=global_stop)
  if not events:dump(dest/'search-progress.json',dict(events=[],search_seconds=science,api_seconds=api_seconds,attempts=0))
  dump(dest/'winner-selection.json',record);selections[arm]=record
 server.close()
 # A budget stop preserves checkpoints; do not finalize or open blind partially.
 if global_stop:dump(out/'STOP.json',dict(reason=global_stop));return
 def task(t):
  arm,init=t;d=out/arm/f'repeat-{init}';w=selections[arm]['winner']
  if w is None:
   d.mkdir();r=dict(seed=init,failed=True,reason='No qualified search winner',seconds=0.);dump(d/'receipt.json',r)
  else:r=long_run(m,w['config'],d,init)
  return arm,r
 results={a:[] for a in ARMS}
 with concurrent.futures.ThreadPoolExecutor(max_workers=15) as pool:
  for arm,r in pool.map(task,[(a,i) for a in ARMS for i in INIT]):results[arm].append(r)
 for a in ARMS:
  r=selections[a];charged=r['search_seconds']+sum(x['seconds'] for x in results[a]);dump(out/a/'complete.json',dict(**r,repeats=results[a],charged_seconds=charged,budget=3600,budget_exceeded=charged>3600))
 dump(out/'complete.json',dict(material=m,seed=seed,shared_seconds=shared,arms=ARMS))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
