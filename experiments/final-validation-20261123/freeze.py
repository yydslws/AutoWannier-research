from common import *

def main():
 assert not (BASE/'freeze.json').exists();assert not (BASE/'scoring/opened.json').exists()
 reg=load(BASE/'registration.json');assert reg['material_order']==MATERIALS;files={str(BASE/'registration.json'):sha(BASE/'registration.json')};completed={};counts=dict(failed_materials=0,screen_attempts=0,endpoint_attempts=0,valid_endpoints=0)
 source=load(BASE/'source.json')
 for n,h in source['solver_sha256'].items():assert sha(ROOT/n)==h
 assert sha(HERE/'README.md')==reg['protocol_sha256']
 for m in MATERIALS:
  p=BASE/'complete'/f'{m}.json';x=load(p);meta=reg['materials'][m];assert x['material']==m and x['eligible']==meta['eligible'];files[str(p)]=sha(p);completed[m]=x
  if not meta['eligible']:
   assert x['failure']==meta['failure'];counts['failed_materials']+=1;continue
  for n,h in meta['input_sha256'].items():assert sha(Path(meta['inputs'])/n)==h
  assert sha(BASE/'development'/m/'spectra.npz')==meta['development_sha256']
  choices=load(BASE/'choices'/f'{m}.json');assert choices==x['choices'];assert sha(BASE/'choices'/f'{m}.json')==x['choices_sha256'];files[str(BASE/'choices'/f'{m}.json')]=x['choices_sha256']
  assert len(x['search'])==14;counts['screen_attempts']+=14
  for metric in ['all_target','Ef_pm2']:
   i=choose_error(x['search'],metric);assert choices['choices'][metric]==i
   selected=x['selected'][metric]
   if i is None:assert selected['failed'];continue
   assert selected['candidate_index']==i and selected['candidate_id']==meta['candidates'][i]['id']
   cfg=dict(meta['candidates'][i]['config'],mlwf_seconds=3600.);key=object_sha(cfg);assert selected['confirmation_key']==key
   rr=x['confirmations'][key];assert [r['seed'] for r in rr]==SEEDS
   si=choose_omega(rr);assert selected['seed_index']==si
   if si is not None:assert selected['receipt']==rr[si] and selected['selected_seed']==rr[si]['seed']
  for i,r in enumerate(x['search']):
   rp=BASE/'search'/m/f'{i:02d}'/'receipt.json';assert sha(rp)==choices['search_receipt_sha256'][str(i)];assert load(rp)==r;files[str(rp)]=sha(rp)
  groups=[('search',None,x['search'])]+ [('confirmation',k,rr) for k,rr in x['confirmations'].items()]+[('control',k,rr) for k,rr in x['controls'].items()]
  for kind,key,rows in groups:
   if kind=='control':assert [r['seed'] for r in rows]==SEEDS[:3]
   for i,r in enumerate(rows):
    if kind=='search' and r.get('structural'):assert r['failed'] and meta['candidates'][i]['error'];continue
    counts['endpoint_attempts']+=1;out=Path(r['output']);cfg=load(out/'config.json');assert object_sha(cfg)==r['config_sha256'];assert cfg['mlwf_initial_global_seed']==r['seed']
    if kind=='search':expected=dict(meta['candidates'][i]['config'],mlwf_initial_global_seed=SEARCH_SEED)
    elif kind=='control':expected=dict(meta['controls'][key],mlwf_initial_global_seed=r['seed'])
    else:
     indices=[j for j in choices['choices'].values() if j is not None and object_sha(dict(meta['candidates'][j]['config'],mlwf_seconds=3600.))==key];assert indices
     expected=dict(meta['candidates'][indices[0]]['config'],mlwf_initial_global_seed=r['seed'],mlwf_seconds=3600.)
    assert cfg==expected;assert cfg[SWITCH] and cfg['mlwf_backend']=='native'
    receipt=out/'receipt.json';assert load(receipt)==r;files[str(receipt)]=sha(receipt);files[str(out/'config.json')]=sha(out/'config.json')
    if r['failed']:continue
    assert valid(r);assert r['converged']==(r['gradient']<=cfg['mlwf_g_tol']);assert all(np.isfinite(v) and 0<=v<1e-8 for v in r['constraints'].values())
    for n,h in r['endpoint_sha256'].items():assert sha(out/'model'/n)==h;files[str(out/'model'/n)]=h
    counts['valid_endpoints']+=1
  assert set(x['controls'])=={'start-A-standard','direct-SCDM-standard'}
 dump(BASE/'audit-before-scoring.json',dict(passed=True,counts=counts,holdout_accessed=False,materials=MATERIALS,all_choices_recomputed=True,all_input_config_endpoint_hashes_verified=True))
 files[str(BASE/'audit-before-scoring.json')]=sha(BASE/'audit-before-scoring.json')
 dump(BASE/'freeze.json',dict(materials=MATERIALS,registration_sha256=sha(BASE/'registration.json'),files=files,blind_sha256=reg['blind']['sha256'],source=source,counts=counts,holdout_accessed=False))
 print('Frozen all materials and choices; holdout remains unopened',counts,flush=True)
if __name__=='__main__':main()
