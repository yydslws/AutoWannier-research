"""Convergence pilot only. No blind evaluation or candidate selection by test error."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from prepare import ROOT, SEEDS, dump, prepare


def run(config, inputs, output, seconds, resume=False):
    receipt=output/'receipt.json'
    if receipt.exists():
        if not resume:raise SystemExit('Existing pilot receipt; use explicit --resume to reuse, never retry')
        if json.loads((output/'config.json').read_text())!=config:
            raise SystemExit('Resume configuration differs from original pilot')
        return json.loads(receipt.read_text())
    if (output/'config.json').exists():
        raise SystemExit('Incomplete pilot has no receipt; preserve and audit before any recovery')
    output.mkdir(parents=True,exist_ok=True)
    cfg=output/'config.json';dump(cfg,config)
    with (output/'solve.log').open('w') as f:
        start=time.monotonic()
        try:
            p=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),
                str(ROOT/'sparse_calc_scdm_frozen_band.jl'),
                '--config',str(cfg),'--deeph_dir',str(inputs),'--scdm_dir',str(output)],
                stdout=f,stderr=subprocess.STDOUT,timeout=seconds)
            rc=p.returncode
        except subprocess.TimeoutExpired:
            rc=124
    result=dict(returncode=rc,elapsed_seconds=time.monotonic()-start,output=str(output))
    report=output/'disentangle-report.json'
    if rc==0 and report.exists():
        r=json.loads(report.read_text())
        result.update(gradient=r['MLWF_projected_gradient_inf'],
            smv_residual=r['disentangle']['projector_residual'],
            mlwf_converged=r['MLWF_projected_gradient_inf']<=1e-6,
            smv_converged=r['disentangle']['projector_residual']<=1e-7,
            initialization_sha256=r['initialization_sha256'])
    dump(output/'receipt.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('material',choices=['MoTe2','ZrS2','GaS']);p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--minimum-cap',type=int,choices=[40,120,300],default=40)
    a=p.parse_args();base=Path(os.environ.get('AW_META_ROOT',str(Path(os.environ['AW_DATA'])/'meta-agent')))
    cfgdir=base/'pilot-configs'/a.material;inputs=base/'inputs'/a.material
    if not cfgdir.exists():raise SystemExit('Run prepare.py with validated inputs first')
    if a.material=='MoTe2' and not a.smoke:raise SystemExit('MoTe2 is engineering smoke only; pass --smoke')
    pilot=base/'pilot'/a.material
    selected=None
    if not a.smoke:
        select_cfg=json.loads((cfgdir/'select-random6.json').read_text())
        r=run(select_cfg,inputs,pilot/'select-random6',1800,a.resume)
        if r['returncode']:raise SystemExit('Pilot selection failed; see receipt')
        selected=json.loads((pilot/'select-random6/window-search.json').read_text())['best_theta']
    all_results=[]
    for limit in ((40,) if a.smoke else (40,120,300)):
        results=[]
        for family in (['default'] if a.smoke else ['default','random6-winner']):
            for seed in SEEDS:
                c=json.loads((cfgdir/('%ds-%d.json'%(limit,seed))).read_text())
                if family!='default':c['window_parameters']=selected
                out=pilot/('%ds'%limit)/family/str(seed)
                print('Running',a.material,limit,family,seed,flush=True)
                r=run(c,inputs,out,limit+40+300,a.resume)
                r.update(family=family,seed=seed,limit_seconds=limit);results.append(r)
                dump(pilot/'progress.json',all_results+results)
        hashes=[r.get('initialization_sha256') for r in results if r['returncode']==0]
        for family in sorted({r['family'] for r in results}):
            hs=[r.get('initialization_sha256') for r in results if r['family']==family and r['returncode']==0]
            if len(hs)!=len(set(hs)):raise SystemExit('Initialization seeds were ineffective')
        all_results+=results
        converged=sum(r.get('mlwf_converged',False) for r in results)
        summary=dict(material=a.material,engineering_only=a.smoke,mlwf_seconds=limit,
            converged=converged,total=len(results),results=all_results,
            selected_seconds=limit if a.smoke or converged>=5 or limit==300 else None)
        dump(pilot/'summary.json',summary)
        print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
        if a.smoke or (converged>=5 and limit>=a.minimum_cap):break

if __name__=='__main__':main()
