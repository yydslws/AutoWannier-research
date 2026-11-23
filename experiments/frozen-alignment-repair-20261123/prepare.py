from common import *

def main():
 assert not (HERE/'registration.json').exists()
 prior=BASE.parent/'convergence-seeds-20261123';old=load(ROOT/'experiments/convergence-seeds-20261123/registration.json');structured=BASE.parent/'structured-controls-20261122'
 reg=dict(materials={},GaSe=old['GaSe'],protocol_sha256=sha(HERE/'README.md'),holdout_accessed=False)
 for m in MATERIALS:
  r=old['materials'][m];cfg=r['config'];seed=SEEDS[:3]
  with np.load(prior/'development'/m/'spectra.npz') as d:k,ref=d['k'],d['reference']
  reg['materials'][m]=dict(inputs=r['inputs'],input_sha256=r['input_sha256'],config=cfg,seeds=seed,source='preceding frozen '+r['selected_arm'])
  folder=BASE/'development'/m;folder.mkdir(parents=True,exist_ok=False);np.savez(folder/'spectra.npz',k=k,reference=ref)
 for m in ['ZrS2','MoTe2','MoS2','SnSe2','ZrSe2','InSe','GaSe']:
  local=load(structured/'seven'/m/'registration.json');cfg=next(iter(local['jobs'].values()))['config'];cfg={k:v for k,v in cfg.items() if k!='mlwf_initial_global_seed'};pre=local['materials'][m]['inputs']
  hashes={n:sha(Path(pre)/n) for n in ['hamiltonians_pred.h5','overlaps.h5','orbital_types.dat','rlat.dat','site_positions.dat']}
  if m!='GaSe':reg['materials'][m]=dict(inputs=pre,input_sha256=hashes,config=cfg,seeds=[2026111921,2026111922,2026111923],source='prior lower-window A')
  else:
   reg['GaSe']['input_sha256']=hashes
   # Supply data-preparation configuration to the common server.
   reg['materials']['GaSe']=dict(inputs=pre,input_sha256=hashes,config=cfg,seeds=[2026111921,2026111922,2026111923],source='A original and lower window')
  with np.load(structured/'seven'/m/'development.npz') as d:k,ref=d['k'],d['reference']
  folder=BASE/'development'/m;folder.mkdir(parents=True,exist_ok=False);np.savez(folder/'spectra.npz',k=k,reference=ref)
 for m,r in reg['materials'].items():
  r['development_sha256']=sha(BASE/'development'/m/'spectra.npz');r['config_sha256']=config_sha(r['config'])
 reg['solver_sha256']={str(p.relative_to(ROOT)):sha(p) for p in list(ROOT.glob('*.jl'))+list((ROOT/'jobs').glob('*.jl'))}
 dump(HERE/'registration.json',reg)
if __name__=='__main__':main()
