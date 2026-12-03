from pathlib import Path
import json
def read(p):return json.loads(p.read_text())
base=Path.cwd().parent
bulk=base/'bulk-literature-20261201/wannier-sample'
reg=read(bulk/'registry.json')['materials']
t=base/'campaign-20261128/task5-3d'
for m in ('Si','GaAs'):
 r=t/'runs'/m
 u=read(r/'run.json')
 reg[m]=dict(inputs=str(t/'dft'/m/'preprocessed'),dev_kpoints=str(t/'kpoints'/f'{m}-dev256.json'),projection_orbitals=read(t/'configs'/f'{m}.json')['target']['orbitals'],target_count=u['target_count'],target_offset=u['target_offset'],kmesh=[12]*3)
for m,e in reg.items():
 r=t/'runs'/m if m in ('Si','GaAs') else base/'large-system-perf-20261202/stage2/r16'/('bulk-PtS2' if m=='PtS2' else m)
 choices=[]
 for p in sorted(r.rglob('receipt.json')):
  cfg=p.parent/'config.json'
  if not cfg.exists() or not (p.parent/'model/H_k_wann.h5').exists():continue
  c=read(cfg);receipt=read(p)
  if c['num_wann']==e['target_count'] and c['kmesh']==e['kmesh'] and not receipt.get('failed'):
   choices.append((receipt.get('development',{}).get('all_target',{}).get('RMS_meV',float('inf')),str(p.parent/'model')))
 e['ours_equal_wf_model']=min(choices)[1]
Path('registry.json').write_text(json.dumps({'materials':reg},indent=2))
