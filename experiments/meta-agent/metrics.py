"""Common-target DEVELOPMENT diagnostics. Model dimension never changes the target."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO, Model
from prepare import MATERIALS


def compare(reference,prediction,ef):
    if reference.shape!=prediction.shape or not np.all(np.isfinite(prediction)):
        raise ValueError('Missing/nonfinite common target bands')
    delta=1000*(prediction-reference)
    mask=abs(reference-ef)<=2
    if not mask.any():raise ValueError('No common target states near physical Ef')
    def stats(x):return dict(RMS_meV=float(np.sqrt(np.mean(x*x))),max_meV=float(np.max(abs(x))))
    return dict(all_target=stats(delta),Ef_pm2=stats(delta[mask]),
        per_band_RMS_meV=np.sqrt(np.mean(delta*delta,axis=0)).tolist(),
        per_band_error2_meV2=np.mean(delta*delta,axis=0).tolist(),
        energy_regions={name:(stats(delta[m]) if m.any() else None) for name,m in
            [('below_Ef_minus2',reference<ef-2),('Ef_pm2',mask),('above_Ef_plus2',reference>ef+2)]})


def development(material,inputs,model_dir,points,expected_offset,reference=None):
    offset,count,_=MATERIALS[material]
    report=json.loads((Path(model_dir)/'disentangle-report.json').read_text())
    actual=report['windows']['semicore_bands']
    if actual!=expected_offset:
        raise ValueError('Actual semicore boundary changed the registered model band mapping')
    ao=AO(inputs) if reference is None else None
    reference=ao.bands(points)[:,offset:offset+count] if reference is None else reference
    ef=json.loads((Path(inputs)/'info.json').read_text())['fermi_level']
    model=Model(model_dir,mesh=12)
    start=offset-expected_offset
    if start<0 or start+count>model.h.shape[-1]:
        raise ValueError('Model does not cover all registered common target bands')
    prediction=model.bands(points)[:,start:start+count]
    result=compare(reference,prediction,ef)
    result.update(model_num_wann=int(model.h.shape[-1]),model_target_slice=[start,start+count],
        gradient=report['MLWF_projected_gradient_inf'] if report.get('MLWF_performed',True) else None,
        mlwf_performed=report.get('MLWF_performed',True),mlwf_converged=report.get('MLWF_converged'),
        smv_iterations=report['disentangle'].get('iterations'),
        smv_residual=report['disentangle']['projector_residual'],
        initialization_sha256=report['initialization_sha256'],split='development')
    return result
