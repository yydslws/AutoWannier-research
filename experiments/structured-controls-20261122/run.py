"""Fixed development-only searches, then immutable choices and seed confirmation."""
from common import *
from concurrent.futures import ThreadPoolExecutor

def one(m,cfg,out,seed):
 server=Server(m,out.name)
 try:return run_evaluation(m,cfg,out,seed,server)
 finally:server.close()

def search(m,arm):
 r=verify_inputs(m);out=BASE/'search'/m/arm;out.mkdir(parents=True,exist_ok=False)
 b=r['baseline'];winner=dict(index=-1,config=b['config'],loss=loss(b['arms'][b['selected']]),origin='baseline-'+b['selected'])
 events=[];server=Server(m,arm)
 try:
  for i,p in enumerate(r['candidates'][arm]):
   path=out/f'candidate-{i:02d}';cfg=p['config']
   if p['error']:
    path.mkdir();receipt=dict(material=m,seed=SEARCH_SEED,failed=True,converged=False,charged_science_seconds=600.,failure=dict(kind='structural',message=p['error']))
    dump(path/'receipt.json',receipt)
   else:
    if server.process.poll() is not None:server.close();server=Server(m,arm+'-restart-'+str(i))
    receipt=run_evaluation(m,cfg,path,SEARCH_SEED,server)
   events.append(dict(index=i,proposal=p,receipt=receipt))
   if loss(receipt) is not None and loss(receipt)<winner['loss']:winner=dict(index=i,config=cfg,loss=loss(receipt),origin=arm)
   dump(out/'progress.json',dict(events=events,winner=winner));print(m,arm,i,loss(receipt),flush=True)
  dump(out/'complete.json',dict(material=m,arm=arm,attempts=12,events=events,winner=winner))
 finally:server.close()
 return winner

def controls(m):
 out=BASE/'confirm'/m;assert not out.exists()
 with ThreadPoolExecutor(max_workers=2) as pool:winners=dict(zip(['G','J'],pool.map(lambda a:search(m,a),['G','J'])))
 choices=BASE/'choices'/f'{m}.json';dump(choices,dict(winners=winners,registration_sha256=sha(HERE/'registration.json')))
 out.mkdir(parents=True);refs={};computed={};prior=load(Path(load(HERE/'registration.json')['prior_root'])/'confirm'/m/'complete.json')
 for arm,w in winners.items():
  cfg=w['config'];key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
  if key not in computed:
   saved=prior['methods']['baseline']
   if saved['config']==cfg:
    assert [r['seed'] for r in saved['receipts']]==CONFIRM_SEEDS
    computed[key]=dict(config=cfg,receipts=saved['receipts'],reused_from='prior baseline confirmation')
   else:
    with ThreadPoolExecutor(max_workers=3) as pool:rr=list(pool.map(lambda s:one(m,cfg,out/key/f'seed-{s}',s),CONFIRM_SEEDS))
    computed[key]=dict(config=cfg,receipts=rr,reused_from=None)
  refs[arm]=computed[key]
 dump(out/'complete.json',dict(material=m,methods=refs,choices_sha256=sha(choices)))

def seven(m):
 reg=load(HERE/'registration.json')['seven'][m];folder=Path(reg['folder']);local=load(folder/'registration.json')
 for name,h in reg['wrapper_sha256'].items():assert sha(folder/name)==h
 for p,h in {**reg['old_endpoint_hashes'],**reg['solver_hashes']}.items():assert sha(p)==h
 def solve(key):
  log=folder/(key.replace('/','-')+'.log')
  with log.open('w') as f:
   result=subprocess.run([os.environ['AW_JULIA'],'--project='+local['original_solver'],str(folder/'solve.jl'),key],stdout=f,stderr=subprocess.STDOUT,timeout=1800)
  assert result.returncode==0,(key,result.returncode)
 with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(solve,local['jobs']))
 with np.load(folder/'development.npz') as d:q,ref=d['k'],d['reference']
 rows=[]
 for key,j in local['jobs'].items():
  p=folder/'runs'/key;report=load(p/'report.json');assert load(p/'config.json')==j['config']
  row=dict(material=m,seed=j['seed'],failed=report['failed'],converged=report.get('converged',False),stop=report.get('stop'),error=report.get('error'),output=str(p))
  if not row['failed']:
   pred=Model(p,mesh=16).bands(q)[:,:j['config']['common_target_count']];row['metrics']=metrics(ref,pred,j['config']['fermi_level'])
  old=next(x for x in reg['old_rows'] if x['seed']==j['seed']);row['old']=old
  row['delta_RMS_meV']=None if row['failed'] or old['failed'] else row['metrics']['all_target']['RMS_meV']-old['metrics']['all_target']['RMS_meV']
  rows.append(row)
 for p,h in reg['old_endpoint_hashes'].items():assert sha(p)==h
 dump(folder/'complete.json',dict(rows=rows,holdout_accessed=False,changed_only_lower=True))

if __name__=='__main__':globals()[sys.argv[1]](sys.argv[2])
