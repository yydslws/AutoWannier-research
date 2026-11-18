"""Freeze shell actions using AO DEVELOPMENT projections; never read blind points."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import scipy.linalg as la
from metrics import AO
from prepare import ROOT, MATERIALS, dump, digest


def shells(inputs):
    atoms=list(map(int,(inputs/'element.dat').read_text().split()))
    types=[list(map(int,s.split())) for s in (inputs/'orbital_types.dat').read_text().splitlines()]
    groups={};start=1
    for atom,(z,tt) in enumerate(zip(atoms,types),1):
        radial={}
        for l in tt:
            r=radial.get(l,0)+1;radial[l]=r
            key=f'Z{z}-l{l}-r{r}'
            groups.setdefault(key,dict(id=key,element=z,l=l,radial=r,indices=[],atoms=[]))
            groups[key]['indices']+=list(range(start,start+2*l+1))
            groups[key]['atoms'].append(atom);start+=2*l+1
    return list(groups.values())


def build(material,inputs):
    cfg=json.loads((ROOT/'experiments/window-search/configs'/f'{material}-auto.json').read_text())
    points=np.array(cfg['window_search_train_kpoints'])
    offset,count,_=MATERIALS[material]
    ao=AO(inputs);projection=[];reference=[]
    for k in points:
        phase=np.exp(2j*np.pi*(ao.r@k))
        h=np.einsum('r,rij->ij',phase,ao.h);s=np.einsum('r,rij->ij',phase,ao.s)
        h=(h+h.conj().T)/2;s=(s+s.conj().T)/2
        e,c=la.eigh(h,s);sv,su=la.eigh(s)
        lowdin=(su*np.sqrt(sv))@su.conj().T@c
        projection.append(abs(lowdin)**2);reference.append(e)
    # Rows are AO orbitals, columns ordered AO bands. Mean only over development.
    p=np.mean(projection,axis=0);groups=shells(inputs)
    base=set(cfg['target_orbitals']);selected=[]
    for g in groups:
        intersection=base.intersection(g['indices'])
        if intersection and intersection!=set(g['indices']):
            raise ValueError('Baseline contains an incomplete symmetry shell '+g['id'])
        if intersection:selected.append(g['id'])
    actions=[];seen=set()
    def add(name,kind,ids,model_offset,reason):
        indices=sorted({i for g in groups if g['id'] in ids for i in g['indices']})
        key=(tuple(indices),model_offset)
        if key in seen:return
        if model_offset>offset or model_offset+len(indices)<offset+count:return
        seen.add(key)
        actions.append(dict(id=name,kind=kind,shells=sorted(ids),target_orbitals=indices,
            num_wann=len(indices),registered_model_offset=model_offset,
            semicore_min_bands=0 if model_offset==0 else cfg['semicore_min_bands'],
            model_target_slice=[offset-model_offset,offset-model_offset+count],reason=reason))
    add('baseline','baseline',selected,offset,'Original complete-shell target')
    for g in groups:
        if g['id'] in selected:continue
        add('add-'+g['id'],'augmentation',selected+[g['id']],offset,'Add a complete species/radial/angular shell')
        for old in groups:
            if old['id'] in selected and (old['element'],old['l'])==(g['element'],g['l']):
                ids=[x for x in selected if x!=old['id']]+[g['id']]
                add('replace-'+old['id']+'-with-'+g['id'],'replacement',ids,offset,'Equal-dimension radial-shell replacement')
    # Include semicore with actual AO shell support, not a cutoff change alone.
    # Greedy complete-shell augmentation until each excluded band has >=90% mean
    # Lowdin coverage and the fixed ordered target fits. Freeze before formal runs.
    core=list(selected)
    def covered(ids):
        rows=[i-1 for g in groups if g['id'] in ids for i in g['indices']]
        return p[rows,:offset].sum(axis=0),len(rows)
    remaining=[g for g in groups if g['id'] not in core]
    while True:
        coverage,n=covered(core)
        if n>=offset+count and np.all(coverage>=.90):break
        if not remaining:raise ValueError('Cannot cover semicore with available complete shells')
        gap=np.maximum(.90-coverage,0)
        g=min(remaining,key=lambda g:(-float(np.dot(p[np.array(g['indices'])-1,:offset].sum(axis=0),gap)),g['id']))
        core.append(g['id']);remaining.remove(g)
    add('include-semicore','semicore',core,0,'Complete shells cover >=90% of each excluded AO band on development points')
    return dict(material=material,split='development',target=[offset,offset+count],
        input_sha256={n:digest(inputs/n) for n in ('orbital_types.dat','hamiltonians_pred.h5','overlaps.h5')},
        point_sha256=digest(ROOT/'experiments/window-search/configs'/f'{material}-auto.json'),
        shells=groups,actions=actions,mean_lowdin_projection=p[:,offset:offset+count].tolist(),
        semicore_coverage=covered(core)[0].tolist())


def gap_scores(catalog,per_band_error2):
    p=np.array(catalog['mean_lowdin_projection']);w=np.array(per_band_error2)
    if w.shape!=(p.shape[1],) or not np.all(np.isfinite(w)) or np.any(w<0):
        raise ValueError('Invalid development error weights')
    if w.sum()==0:w=np.ones_like(w)
    return {a['id']:float(np.dot(p[np.array(a['target_orbitals'])-1].sum(axis=0),w)/w.sum())
            for a in catalog['actions']}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('material',choices=['ZrS2','GaS'])
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise SystemExit('Refusing to replace a frozen catalog')
    dump(args.output,build(args.material,Path(os.environ['AW_DATA'])/'meta-agent/inputs'/args.material))
