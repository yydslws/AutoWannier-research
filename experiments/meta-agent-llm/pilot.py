"""Fixed candidate pilot: shared deterministic short runs, three long repeats."""
import concurrent.futures,json,sys
import numpy as np
from scipy.stats import spearmanr,kendalltau,rankdata
from common import *
SCHEDULES=[(40,15),(120,45),(240,90),(480,180)]
def candidates(m):
 r=registration(m);b=short_config(r['config']);n=b['num_wann'];s=b['scdm_sigma'];out=[('baseline',b)]
 def add(name,**kw):out.append((name,dict(b,**kw)))
 add('capacity3',num_wann=n+3);add('capacity6',num_wann=n+6)
 add('mu_low',scdm_mu=b['scdm_mu']-.5*s);add('mu_high',scdm_mu=b['scdm_mu']+.5*s)
 add('sigma_narrow',scdm_sigma=.7*s);add('sigma_wide',scdm_sigma=1.4*s)
 add('freeze_narrow',scdm_frozen_bounds=[-1.5,1.5])
 # Zr 4-band semicore; Ga 10-band d block above the lowest two excluded bands.
 offset=0 if m=='ZrS2' else 2;p=b['common_target_offset']-offset
 add('semicore',scdm_exclude_bands=offset,scdm_frozen_prefix=p,num_wann=n+p,scdm_mu=b['scdm_mu']+s,scdm_sigma=2*s)
 add('gaussian',scdm_entanglement='gaussian')
 add('capacity3_broad',num_wann=n+3,scdm_sigma=3*s)
 add('capacity6_broad',num_wann=n+6,scdm_sigma=3*s)
 add('gaussian_broad',scdm_entanglement='gaussian',scdm_sigma=3*s)
 return out
def run(m):
 out=BASE/'pilot'/m;out.mkdir(parents=True,exist_ok=False);reg,q,ref=development(m)
 cs=candidates(m);dump(out/'candidates.json',[dict(name=n,config=c) for n,c in cs])
 server=Server(m,out)
 try:
  for name,c in cs:
   start=time.monotonic();result=server.invoke(c,out/name/'short-40',240)
   if result['success']:
    try:endpoint(result['report']);result['metrics']=evaluate(out/name/'short-40',q,ref,c)
    except Exception as e:result.update(success=False,error=str(e))
   result['total_seconds']=time.monotonic()-start;dump(out/name/'short-40.json',result)
 finally:server.close()
 tasks=[(name,c,seed) for name,c in cs for seed in INIT]
 def task(t):
  name,c,seed=t
  return long_run(m,c,out/name/f'long-{seed}',seed)
 with concurrent.futures.ThreadPoolExecutor(max_workers=15) as pool:
  for _ in pool.map(task,tasks):pass
 summarize(m,40)
def summarize(m,steps):
 out=BASE/'pilot'/m;rows=[]
 for name,c in candidates(m):
  s=json.loads((out/name/f'short-{steps}.json').read_text());rr=[json.loads((out/name/f'long-{seed}'/'receipt.json').read_text()) for seed in INIT]
  vals=[float('inf') if r['failed'] else r['metrics']['all_target']['RMS_meV'] for r in rr];v=float(np.median(vals))
  rows.append(dict(name=name,short=None if not s['success'] else s['metrics']['all_target']['RMS_meV'],long=v if np.isfinite(v) else None,long_repeats=[None if not np.isfinite(x) else x for x in vals],converged=sum(r.get('converged',False) for r in rr),short_iterations=s.get('report',{}).get('MLWF_iterations_actual'),short_seconds=s.get('report',{}).get('MLWF_seconds'),error=s.get('error')))
 valid=[r for r in rows if r['short'] is not None and r['long'] is not None];x=[r['short'] for r in valid];y=[r['long'] for r in valid]
 rho=float(spearmanr(x,y).statistic) if len(valid)>=2 else None;tau=float(kendalltau(x,y).statistic) if len(valid)>=2 else None
 for r,a,b in zip(valid,rankdata(x),rankdata(y)):r.update(short_rank=float(a),long_rank=float(b))
 if rho is not None and not np.isfinite(rho):rho=None
 if tau is not None and not np.isfinite(tau):tau=None
 top=lambda k:{r['name'] for r in sorted(valid,key=lambda r:r[k])[:3]};overlap=len(top('short')&top('long'))
 result=dict(material=m,steps=steps,paired_valid=len(valid),spearman=rho,kendall=tau,top3_overlap=overlap,passed=len(valid)>=8 and rho is not None and tau is not None and rho>=.7 and tau>=.5 and overlap>=2,rows=rows)
 dump(out/f'correlation-{steps}.json',result);print(json.dumps(result),flush=True);return result
def augment(m):
 out=BASE/'pilot'/m;reg,q,ref=development(m);cs=candidates(m)[10:];dump(out/'supplement-candidates.json',[dict(name=n,config=c) for n,c in cs]);server=Server(m,out/'server-supplement')
 try:
  for name,c in cs:
   r=server.invoke(c,out/name/'short-40',240)
   if r['success']:
    try:endpoint(r['report']);r['metrics']=evaluate(out/name/'short-40',q,ref,c)
    except Exception as e:r.update(success=False,error=str(e))
   dump(out/name/'short-40.json',r)
 finally:server.close()
 with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
  for _ in pool.map(lambda t:long_run(m,t[1],out/t[0]/f'long-{t[2]}',t[2]),[(n,c,i) for n,c in cs for i in INIT]):pass
 summarize(m,40)
if __name__=='__main__':
 m=sys.argv[1]
 if len(sys.argv)==2:run(m)
 elif sys.argv[2]=='supplement':augment(m)
 else:
  steps=int(sys.argv[2]);seconds=dict(SCHEDULES)[steps];reg,q,ref=development(m);out=BASE/'pilot'/m;server=Server(m,out/f'server-{steps}')
  try:
   for name,c in candidates(m):
    cfg=short_config(c,steps,seconds);r=server.invoke(cfg,out/name/f'short-{steps}',max(240,seconds+60))
    if r['success']:
     try:endpoint(r['report']);r['metrics']=evaluate(out/name/f'short-{steps}',q,ref,cfg)
     except Exception as e:r.update(success=False,error=str(e))
    dump(out/name/f'short-{steps}.json',r)
  finally:server.close()
  summarize(m,steps)
