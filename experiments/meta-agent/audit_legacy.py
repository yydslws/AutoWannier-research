"""Verify GitHub blob provenance/input matches and extract historical 635-meV evidence."""
import hashlib
import json
import os
from pathlib import Path
from prepare import dump,digest

base=Path(os.environ['AW_DATA'])/'meta-agent';ref=base/'overlap-investigation/github-reference'
tree=json.loads((ref/'tree.json').read_text());abtree=json.loads((ref/'ablation-tree.json').read_text())
files={}
for directory,t in [(ref,tree),(ref/'ablation-b3b1ef9',abtree)]:
    entries={x['path']:x['sha'] for x in t['tree'] if x['type']=='blob'}
    for rel,sha in entries.items():
        p=directory/rel if directory==ref else directory/Path(rel).name if rel.startswith('experiments/ablation/') else None
        if p is None or not p.is_file():continue
        data=p.read_bytes();actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if actual!=sha:
            files[str(p)]=dict(valid_git_blob=False,note='Partial/unverified download; never use as evidence');continue
        files[str(p)]=dict(valid_git_blob=True,git_blob_sha1=sha,sha256=digest(p))
plan=json.loads((ref/'ablation-b3b1ef9/plan.json').read_text());matches={}
for material in ('ZrS2','GaS'):
    rows={}
    for remote,expected in plan['input_sha256'].items():
        if f'/{material}/preprocessed/' not in remote:continue
        local=base/'inputs'/material/Path(remote).name
        actual=digest(local);rows[local.name]=dict(expected=expected,actual=actual,matches=actual==expected,source_path=remote)
        if actual!=expected:raise ValueError('Historical input mismatch: '+str(local))
    matches[material]=rows
results=json.loads((ref/'ablation-b3b1ef9/results.json').read_text())
search=[r for r in results['rows'] if r['material']=='ZrS2' and r['variant']=='search']
diag=json.loads((ref/'ablation-b3b1ef9/diagnostic-analysis.json').read_text())
convergence=[]
for o in diag['objects']:
    if o['material']!='ZrS2':continue
    row=dict(id=o['id'],source_model=o['model'],initial_all_RMS_meV=o['evaluation']['all_target']['RMS_meV'],runs={})
    for name,run in o['runs'].items():
        r=run.get('result') or {};samples=r.get('samples') or [];last=samples[-1] if samples else {}
        row['runs'][name]=dict(strict=r.get('strict'),gradient=r.get('gradient'),all_target=last.get('all_target'),
                              near=last.get('Ef_pm2'),max_band_change_meV=last.get('band_change_max_meV'))
    convergence.append(row)
output=base/'overlap-investigation/legacy-evidence.json'
if output.exists():raise SystemExit('Refusing overwrite')
dump(output,dict(reference_files=files,source_commit='b3b1ef9a4c35fbbfb27afd6b9c7a6dcbf9838135',
    legacy_base_commit=plan['base_commit'],input_matches=matches,search_results=search,convergence=convergence,
    exact_PAO_available_in_git=False,note='No original model matrices or radial PAO files are in downloaded evidence. No new blind evaluation.'))
print('Matched historical inputs:',{m:len(r) for m,r in matches.items()})
print(output)
