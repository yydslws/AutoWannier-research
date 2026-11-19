"""Finite paired A/B/C/D campaign, diagnostics-only search; no blind data access."""
import argparse,concurrent.futures,hashlib,json,os,select,subprocess,sys,time,resource
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
from policy import RuleAgent
HERE=Path(__file__).parent;BASE=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119'
SEEDS=[2026111911,2026111912,2026111913]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Server:
 def __init__(self,m,out):
  self.log=(out/'server.log').open('w');t=time.monotonic()
  self.p=subprocess.Popen([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'server.jl'),str(HERE/'configs'/f'{m}.json')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
  self.ready=self.receive(180);self.ready['startup_seconds']=time.monotonic()-t
 def receive(self,timeout):
  if not select.select([self.p.stdout],[],[],max(.01,timeout))[0]:self.close();raise TimeoutError('Solver response timeout')
  line=self.p.stdout.readline()
  if not line:raise RuntimeError('Solver exited: '+str(self.p.poll()))
  return json.loads(line)
 def invoke(self,cfg,out,timeout):
  self.p.stdin.write(json.dumps(dict(config=cfg,out=str(out)))+'\n');self.p.stdin.flush()
  return self.receive(timeout)
 def close(self):
  if self.p.poll() is None:self.p.terminate()
  try:self.p.wait(timeout=3)
  except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  self.log.close()
def score(pre,out,points,reference,n0):
 pred=Model(out).bands(points)[:,:n0]
 return metrics(reference,pred,pre.ef)
def config(base,action,theta):
 return dict(base,num_wann=action['num_wann'],target_orbitals=action['pool'],scdm_column_pool=action['pool'],
  scdm_mu=float(theta[0]),scdm_sigma=float(theta[1]),scdm_frozen_bounds=[float(theta[2]),float(theta[3])],use_MLWF=True,mlwf_iterations=40,mlwf_seconds=15.,mlwf_f_tol=0.,mlwf_g_tol=1e-6,mlwf_backend="native")
def run_search(m,seed):
 out=BASE/'runs'/m/str(seed);out.mkdir(parents=True,exist_ok=False)
 reg=json.loads((HERE/'configs'/f'{m}.json').read_text());base=dict(reg['config']);base.pop('mlwf_initial_global_seed',None);actions=reg['actions'];n0=base['common_target_count'];offset=base['common_target_offset']
 for n,h in reg['input_sha256'].items():assert sha(Path(reg['inputs'])/n)==h
 t=time.monotonic();ao=AO(reg['inputs']);points=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()));reference=ao.bands(points)[:,offset:offset+n0]
 server=Server(m,out);common_seconds=time.monotonic()-t
 L=server.ready['L'];U=server.ready['U'];W=U-L
 default=np.array([base['scdm_mu'],base['scdm_sigma'],-2.,2.]);lower=np.minimum([U-.1*W,.05*W,-4.,.5],default);upper=np.maximum([U+.1*W,.2*W,-.5,4.],default)
 dump(out/'shared.json',dict(**server.ready,shared_total_seconds=common_seconds,bounds=[lower.tolist(),upper.tolist()],summary_sha256=sha(HERE/'SUMMARY.md'),registration_sha256=sha(HERE/'configs/registration.json')))
 guard=None;allfinal=[]
 for arm in ('A','A+','B','C','D'):
  dest=out/arm;dest.mkdir();t=time.monotonic();events=[];winner=None;history=[];rng=np.random.default_rng(seed);discrete=np.random.default_rng(seed+50000)
  near_guard=None if arm=='A' else guard
  if arm!='A' and guard is None:
   dump(dest/'winner-selection.json',dict(winner=None,reason='A reference unavailable',search_seconds=0,attempts=0));continue
  stages=1 if arm in ('A','B') else 3;evals=0;obs=dict(split='development',projection=server.ready['projection'],per_band_error2=[1.]*n0,capacity_failure=False,rank_failure=False,gauge_min=None)
  for stage in range(stages):
   if time.monotonic()-t>=1250 or evals>=24:break
   if arm=='A+':
    action=next(a for a in actions if a['id']==('baseline' if stage==0 else f'all-n{n0+3*stage}'));reason='Fixed-rule capacity enumeration; unchanged continuous parameters and full AO pool'
   elif arm in 'AB':action=actions[0];reason='Fixed baseline discrete configuration'
   elif arm=='D':
    proposal=RuleAgent().propose(obs,actions,history,dict(evaluations=24-evals,seconds=1250-(time.monotonic()-t)));action=next(a for a in actions if a['id']==proposal.action_id);reason=proposal.reason
   elif not history:action=actions[0];reason='Registered common baseline'
   else:action=discrete.choice([a for a in actions if a['id'] not in {h['action_id'] for h in history}]);reason='Seeded random untried discrete action'
   dump(dest/f'proposal-{stage}.json',dict(action=action,reason=reason,observation=obs,history=history))
   population=[];losses=[];stagebest=None
   for e in range(1 if arm in ('A','A+') else (24 if arm=='B' else 8)):
    remaining=1250-(time.monotonic()-t)
    if remaining<1:break
    if e==0:theta=default.copy()
    elif e<4:theta=rng.uniform(lower,upper)
    else:
     target=e%4;idx=[i for i in range(4) if i!=target];a,b,c=rng.permutation(idx);mutant=np.clip(population[a]+.8*(population[b]-population[c]),lower,upper);cross=rng.random(4)<.7;cross[rng.integers(4)]=True;theta=np.where(cross,mutant,population[target])
    cfg=config(base,action,theta);d=dest/f'candidate-{evals:02d}';start=time.monotonic();result={};met=None
    try:
     result=server.invoke(cfg,d,remaining)
     if result['success']:
      report=result['report']
      if not (np.isfinite(report['Omega']) and report['orthonormality_error']<1e-8 and report['final_frozen_projector_error']<1e-8 and report['subspace_change_after_MLWF']<1e-8):raise ValueError('Invalid short-MLWF endpoint')
      met=score(ao,d,points,reference,n0)
    except (ValueError,RuntimeError,TimeoutError,OSError) as ex:result=dict(success=False,error=str(ex))
    qualified=met is not None and (near_guard is None or met['Ef_pm2']['RMS_meV']<=near_guard)
    loss=met['all_target']['RMS_meV'] if qualified else float('inf')
    event=dict(index=evals,stage=stage,action_id=action['id'],theta=theta.tolist(),config=cfg,output=str(d),success=met is not None,qualified=qualified,metrics=met,error=result.get('error'),seconds=time.monotonic()-start)
    if result.get('report'):
     report=result['report'];event['gauge_min']=min(x['gauge_min_singular'] for x in report['scdm']['frozen']);event['near_Ef_projection']=report['near_Ef_training_projection_min'];event['short_MLWF']={k:report.get(k) for k in ['MLWF_seconds','MLWF_projected_gradient_inf','MLWF_converged','MLWF_iterations_actual','MLWF_stop_reason','Omega','Omega_initial']}
    events.append(event);evals+=1;dump(dest/'search-progress.json',dict(events=events,search_seconds=time.monotonic()-t,attempts=evals))
    if e<4:population.append(theta);losses.append(loss)
    elif loss<=losses[e%4]:population[e%4]=theta;losses[e%4]=loss
    if qualified and (winner is None or loss<winner['metrics']['all_target']['RMS_meV']):winner=event
    if met is not None and (stagebest is None or met['all_target']['RMS_meV']<stagebest['metrics']['all_target']['RMS_meV']):stagebest=event
    if server.p.poll() is not None:break
   history.append(dict(action_id=action['id'],reason=reason,stage=stage))
   if stagebest:
    obs['per_band_error2']=[v*v for v in stagebest['metrics']['per_band_RMS_meV']];obs['gauge_min']=stagebest.get('gauge_min')
   last=events[-1] if events else {};obs['capacity_failure']='Frozen count' in (last.get('error') or '');obs['rank_failure']='rank' in (last.get('error') or '')
   if server.p.poll() is not None:break
  duration=time.monotonic()-t
  if arm=='A' and winner:guard=max(1.2*winner['metrics']['Ef_pm2']['RMS_meV'],winner['metrics']['Ef_pm2']['RMS_meV']+.2)
  record=dict(material=m,arm=arm,search_seed=seed,winner=winner,near_guard=near_guard,search_seconds=duration,attempts=evals,failures=sum(not e['success'] for e in events),guard_rejections=sum(e['success'] and not e['qualified'] for e in events))
  dump(dest/'winner-selection.json',record);allfinal.append((arm,record))
 server.close()
 # Winners are all fixed before localization. Each child is independently single-threaded.
 def final(task):
  arm,record,init=task;dest=out/arm/f'repeat-{init}';dest.mkdir();start=time.monotonic();winner=record['winner']
  if winner is None:
   receipt=dict(seed=init,failed=True,reason='No qualified search winner',seconds=0.)
  else:
   cfg=dict(winner['config'],use_MLWF=True,mlwf_initial_global_seed=init,mlwf_seconds=600.,mlwf_g_tol=1e-6,mlwf_f_tol=0.,mlwf_iterations=10000000,mlwf_backend='native')
   dump(dest/'config.json',cfg)
   with (dest/'solve.log').open('w') as log:
    try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'sparse_calc_scdm_frozen_band.jl'),'--config',str(dest/'config.json'),'--deeph_dir',reg['inputs'],'--scdm_dir',str(dest)],stdout=log,stderr=subprocess.STDOUT,timeout=770).returncode
    except subprocess.TimeoutExpired:rc=124
   receipt=dict(seed=init,failed=rc!=0,returncode=rc,seconds=time.monotonic()-start,output=str(dest))
   if rc==0:
    try:
     met=score(ao,dest,points,reference,n0);r=json.loads((dest/'disentangle-report.json').read_text());assert r['orthonormality_error']<1e-8 and r['final_frozen_projector_error']<1e-8 and r['subspace_change_after_MLWF']<1e-8
     receipt.update(metrics=met,gradient=r['MLWF_projected_gradient_inf'],converged=r['MLWF_converged'])
    except (ValueError,KeyError,AssertionError,OSError) as ex:receipt.update(failed=True,error=str(ex))
  receipt['seconds']=time.monotonic()-start
  dump(dest/'receipt.json',receipt);return arm,receipt
 tasks=[(arm,record,init) for arm,record in allfinal for init in SEEDS]
 results={a:[] for a in ('A','A+','B','C','D')}
 with concurrent.futures.ThreadPoolExecutor(max_workers=15) as pool:
  for arm,receipt in pool.map(final,tasks):results[arm].append(receipt)
 for arm,record in allfinal:
  repeats=results[arm];charged=record['search_seconds']+sum(r['seconds'] for r in repeats)
  dump(out/arm/'complete.json',dict(**record,repeats=repeats,charged_seconds=charged,budget=3600,budget_exceeded=charged>3600,shared_seconds_separate=common_seconds))
 dump(out/'complete.json',dict(material=m,seed=seed,child_cpu_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,arms=list(results),science_threads_per_child=1,max_concurrent_children=15))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('material',choices=['ZrS2','GaS']);p.add_argument('seed',type=int,choices=[2026111901,2026111902,2026111903]);a=p.parse_args();run_search(a.material,a.seed)
