"""Only process permitted to read the sealed new coordinates, once after freeze."""
from common import *
from concurrent.futures import ThreadPoolExecutor

def material(m,meta,complete,q):
 if not meta['eligible']:return dict(material=m,new_material=m in NEW,eligible=False,failure=meta['failure'])
 # No coordinate file is opened here; q is shared from the sole in-memory read.
 ao=AO(meta['inputs']);o,n=meta['target_offset'],meta['target_count'];ref=ao.bands(q)[:,o:o+n];result=dict(material=m,new_material=m in NEW,eligible=True,confirmations={},controls={},selected={})
 def score(r):
  if r['failed']:return dict(seed=r['seed'],failed=True,error=r.get('error'))
  p=Path(r['output']);pred=Model(p/'model',mesh=16).bands(q)[:,:n]
  return dict(seed=r['seed'],failed=False,converged=r['converged'],Omega=r['Omega'],gradient=r['gradient'],iterations=r['iterations'],stop=r['stop'],mlwf_seconds=r['mlwf_seconds'],test=metrics(ref,pred,meta['fermi_level']),development=r['development'],output=r['output'],report_sha256=r['endpoint_sha256']['disentangle-report.json'])
 for k,rr in complete['confirmations'].items():result['confirmations'][k]=[score(r) for r in rr]
 for a,rr in complete['controls'].items():result['controls'][a]=[score(r) for r in rr]
 for metric,selection in complete['selected'].items():
  r={k:v for k,v in selection.items() if k!='receipt'}
  if not selection['failed']:r['endpoint']=result['confirmations'][selection['confirmation_key']][selection['seed_index']]
  result['selected'][metric]=r
 dump(BASE/'scoring/materials'/f'{m}.json',result);return result

def main():
 freeze=load(BASE/'freeze.json');assert freeze['materials']==MATERIALS
 for p,h in freeze['files'].items():assert sha(p)==h
 reg=load(BASE/'registration.json');assert sha(BASE/'registration.json')==freeze['registration_sha256'];assert reg['blind']['sha256']==freeze['blind_sha256']
 folder=BASE/'scoring';folder.mkdir(exist_ok=True)
 # Exclusive marker prevents any subsequent invocation, including after interruption.
 with (folder/'opened.json').open('x') as f:json.dump(dict(freeze_sha256=sha(BASE/'freeze.json'),coordinate_sha256=freeze['blind_sha256'],seed=reg['blind']['seed'],count=1000,read_count=1),f,indent=2)
 try:
  raw=Path(reg['blind']['path']).read_bytes()  # The only post-generation coordinate read.
  assert hashlib.sha256(raw).hexdigest()==freeze['blind_sha256'];q=np.array(json.loads(raw));del raw;assert q.shape==(1000,3)
  complete={m:load(BASE/'complete'/f'{m}.json') for m in MATERIALS}
  with ThreadPoolExecutor(max_workers=4) as p:rows=list(p.map(lambda m:material(m,reg['materials'][m],complete[m],q),MATERIALS))
  for p,h in freeze['files'].items():assert sha(p)==h
  dump(folder/'results.json',dict(materials=dict(zip(MATERIALS,rows)),coordinate_seed=reg['blind']['seed'],coordinate_sha256=reg['blind']['sha256'],freeze_sha256=sha(BASE/'freeze.json'),historical_test_points_used=False,one_open=True))
  dump(folder/'complete.json',dict(success=True,results_sha256=sha(folder/'results.json'),opened_sha256=sha(folder/'opened.json')))
 except Exception as e:dump(folder/'failed.json',dict(error=str(e),automatic_reopening_allowed=False));raise
if __name__=='__main__':main()
