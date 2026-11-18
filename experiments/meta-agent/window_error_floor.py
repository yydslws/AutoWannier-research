"""Ritz-interlacing bounds forced by active/frozen states, independent of MLWF gauge."""
import argparse
import itertools
import json
import os
from pathlib import Path
import numpy as np
from metrics import AO,Model,compare
from prepare import dump,digest


def forced_interval_error(energies,active,frozen,offset,nw):
    a=energies[np.array(active,dtype=int)-1];f=energies[np.array(frozen,dtype=int)-1]
    a=np.sort(a);f=np.sort(f)
    if len(a)<nw or len(f)>nw:raise ValueError('Infeasible active/frozen dimensions')
    if not set(frozen)<=set(active):raise ValueError('Frozen state outside active space')
    lower=a[:nw].copy();upper=a[-nw:].copy()
    if len(f):
        lower[-len(f):]=np.maximum(lower[-len(f):],f)
        upper[:len(f)]=np.minimum(upper[:len(f)],f)
    target=energies[offset:offset+nw]
    if len(target)!=nw:raise ValueError('Missing fixed common bands')
    unavoidable=np.maximum(np.maximum(lower-target,target-upper),0.)
    return unavoidable,lower,upper


def diagnose(inputs,model_dir,points,ao,energies):
    report=json.loads((model_dir/'disentangle-report.json').read_text())
    offset=4;nw=14
    if report['windows']['semicore_bands']!=offset or len(report['target_orbitals'])!=nw:
        raise ValueError('Only original fixed 14-band ZrS2 mapping is diagnosed here')
    model=Model(model_dir,mesh=12);prediction=model.bands(points)
    error=compare(energies[:,offset:offset+nw],prediction,ao.ef)
    bounds=[];outside_high=[];outside_low=[];missing_target=[]
    for e,active,frozen in zip(energies,report['active_1based'],report['frozen_1based']):
        b,lower,upper=forced_interval_error(e,active,frozen,offset,nw)
        bounds.append(b);outside_high.append(sum(x>offset+nw for x in frozen));outside_low.append(sum(x<=offset for x in frozen))
        missing_target.append(len(set(range(offset+1,offset+nw+1))-set(active)))
    bounds=np.array(bounds)*1000
    # Model eigenvalues on the training grid are invariant under any final MLWF unitary.
    if error['all_target']['RMS_meV']+1e-5<float(np.sqrt(np.mean(bounds*bounds))):
        raise ValueError('Observed training error is below the interlacing lower bound')
    return dict(model=str(model_dir),model_sha256=digest(model_dir/'H_k_wann.h5'),training=error,
        forced_training_RMS_floor_meV=float(np.sqrt(np.mean(bounds*bounds))),
        forced_training_max_floor_meV=float(bounds.max()),per_band_RMS_floor_meV=np.sqrt(np.mean(bounds*bounds,axis=0)).tolist(),
        k_with_frozen_above_target=sum(x>0 for x in outside_high),max_frozen_above_target=max(outside_high),
        k_with_frozen_below_target=sum(x>0 for x in outside_low),k_with_missing_active_targets=sum(x>0 for x in missing_target),
        max_missing_active_targets=max(missing_target),
        interpretation='A nonzero floor follows from the masks alone. It does not quantify how overlap changed those masks or SMV.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise SystemExit('Refusing to overwrite diagnostics')
    base=Path(os.environ['AW_DATA'])/'meta-agent';inputs=base/'inputs/ZrS2';ao=AO(inputs)
    points=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
    energies=ao.bands(points);rows=[]
    for directory in sorted((base/'pilot/ZrS2').rglob('disentangle-report.json')):
        rows.append(diagnose(inputs,directory.parent,points,ao,energies))
    dump(args.output,dict(material='ZrS2',split='training_grid',rows=rows,blind_opened=False,
        note='Not the archived model behind historical 635 meV. No historical causal attribution is made.'))
    print(json.dumps([{k:r[k] for k in ['model','forced_training_RMS_floor_meV','k_with_missing_active_targets','k_with_frozen_above_target']} for r in rows],indent=2))
