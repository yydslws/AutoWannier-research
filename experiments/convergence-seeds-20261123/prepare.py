from common import *

def main():
 assert not (HERE/'registration.json').exists()
 old=load(ROOT/'experiments/structured-controls-20261122/registration.json');prior=Path(old['prior_root']);structured=BASE.parent/'structured-controls-20261122'
 reg=dict(materials={},seeds=SEEDS,selection='Minimum saved single-seed development RMS among frozen baseline/E/R/G/J winners; earlier arm wins exact ties',holdout_accessed=False,reuse=False,reuse_reason='Backend argument forwarding changes solver code version; rerun all eight native 600 s seeds',protocol_sha256=sha(HERE/'README.md'))
 for m in MATERIALS:
  b=load(prior/'baselines'/m/'complete.json');confirm=load(prior/'confirm'/m/'complete.json')['methods'];gj=load(structured/'choices'/f'{m}.json')['winners'];candidates=[]
  candidates.append(dict(arm='baseline',loss=b['arms'][b['selected']]['metrics']['all_target']['RMS_meV'],config=confirm['baseline']['config']))
  for a in ['E','R']:
   w=load(prior/'search'/m/a/'complete.json')['winner'];candidates.append(dict(arm=a,loss=w['loss'],config=w['config']))
  for a in ['G','J']:candidates.append(dict(arm=a,loss=gj[a]['loss'],config=gj[a]['config']))
  winner=min(candidates,key=lambda c:c['loss']);cfg=winner['config'];assert cfg['spread_form']=='log' and cfg['mlwf_backend']=='native' and cfg['mlwf_seconds']==600
  historical=(confirm[winner['arm']] if winner['arm'] in confirm else load(structured/'confirm'/m/'complete.json')['methods'][winner['arm']])
  assert historical['config']==cfg
  folder=BASE/'development'/m;folder.mkdir(parents=True,exist_ok=False)
  with np.load(structured/'metadata'/m/'spectra.npz') as d:np.savez(folder/'spectra.npz',k=d['development_k'],reference=d['development_reference'])
  reg['materials'][m]=dict(inputs=old['materials'][m]['inputs'],input_sha256=old['materials'][m]['input_sha256'],config=cfg,selected_arm=winner['arm'],selection_loss=winner['loss'],candidate_losses={c['arm']:c['loss'] for c in candidates},config_sha256=config_sha(cfg),development_sha256=sha(folder/'spectra.npz'))
  # Only development receipts, no test summaries or test-coordinate files.
  dump(folder/'historical-native600.json',historical['receipts'])
 g=load(structured/'seven/GaSe/registration.json');key=next(iter(g['jobs']));changed=g['jobs'][key]['config'];original=load(BASE.parent/'plus-six-gate-seven-20261122/runs/GaSe/A/2026111921/config.json')
 reg['GaSe']=dict(inputs=g['materials']['GaSe']['inputs'],original_solver=g['original_solver'],original_config=original,lower_changed_config=changed)
 reg['solver_sha256']={str(p.relative_to(ROOT)):sha(p) for p in list(ROOT.glob('*.jl'))+list((ROOT/'jobs').glob('*.jl'))}
 dump(HERE/'registration.json',reg)
if __name__=='__main__':main()
