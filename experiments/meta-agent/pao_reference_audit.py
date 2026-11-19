"""Audit actual archived PAO integrals before using them as a physical reference."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import scipy.integrate as integrate
from exact_preflight import load_archive
from prepare import dump,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--incoming',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise SystemExit('Refusing to overwrite audit directory')
    a.output.mkdir(parents=True)
    base=Path(os.environ['AW_DATA'])/'meta-agent';inputs=base/'inputs/ZrS2'
    script=base/'overlap-investigation/github-reference/archive/exact-pao/exact_pao.py'
    paodir=a.incoming/'source/share/lws/environments/openmx-3.9-overlap/openmx3.9/DFT_DATA19/PAO'
    cfg=dict(deeph_dir=str(inputs),species=['Zr','S','S'],pao_files={s:str(paodir/f'{s}7.0.pao') for s in ['Zr','S']},kmesh=[12,12,1])
    m=load_archive(script);m.initialize(cfg);refs=m.overlaps()
    radial=[]
    for atom,rr in enumerate(m.RAD):
        for l,g,v,interp in rr:
            for r in range(v.shape[1]):
                norm=integrate.simpson(g*g*v[:,r]**2,x=g)
                moment=integrate.simpson(g**4*v[:,r]**2,x=g)/norm
                radial.append(dict(atom_1based=atom+1,species=cfg['species'][atom],l=l,radial_1based=r+1,
                    cutoff_bohr=float(g[-1]),norm=float(norm),rms_radius_bohr=float(np.sqrt(moment)),
                    rms_radius_Angstrom=float(np.sqrt(moment)*m.BOHR)))
    dump(a.output/'radial.json',dict(radial=radial,config=cfg,
        pao_sha256={s:digest(Path(f)) for s,f in cfg['pao_files'].items()},archive_sha256=digest(script)))
    # Two onsite species and four strongest non-onsite geometries, covering
    # atom pairs; never use only onsite agreement as PAO identity proof.
    keys=[]
    for atom in (1,2):
        k=(0,0,0,atom,atom)
        if k in refs:keys.append(k)
    used_pairs=set()
    for k in sorted(refs,key=lambda k:-float(np.linalg.norm(refs[k]))):
        if k[:3]==(0,0,0) and k[3]==k[4]:continue
        pair=tuple(sorted((k[3],k[4])))
        if pair not in used_pairs:
            keys.append(k);used_pairs.add(pair)
        if len(keys)>=6:break
    B=np.loadtxt(inputs/'rlat.dat');b=(B@np.array([1/12,0.,0.]))*m.BOHR
    previous={};allrows=[];started=time.monotonic()
    for quality in [(40,24,24),(80,48,32),(160,96,48),(240,140,48)]:
        current=[]
        for key in keys:
            t=time.monotonic();got=m.block(key,quality,np.array([np.zeros(3),b,-b]));ref=refs[key]
            delta=got[0]-ref;ratio=float(np.max(abs(delta)/(1e-6+1e-3*abs(ref))))
            rev=tuple(-np.array(key[:3]))+(key[4],key[3])
            reverse=m.block(rev,quality,np.array([b]))[0]
            expected=got[1].T*np.exp(1j*b@(m.lat@np.array(key[:3])))
            row=dict(key=list(key),quality=list(quality),seconds=time.monotonic()-t,b0_max_abs=float(abs(delta).max()),
                     b0_mixed_tolerance_ratio=ratio,b0_pass=ratio<1,
                     direct_reverse_max_error=float(np.max(abs(reverse-expected))),
                     negative_b_conjugation_max_error=float(np.max(abs(got[2]-got[1].conj()))),
                     previous_quality_change_max_abs=float(np.max(abs(got-previous[key]))) if key in previous else None)
            previous[key]=got;current.append(row);allrows.append(row)
            dump(a.output/'progress.json',dict(rows=allrows,elapsed_seconds=time.monotonic()-started))
            print(json.dumps(row),flush=True)
        dump(a.output/('quality-'+'-'.join(map(str,quality))+'.json'),dict(rows=current,all_b0_pass=all(r['b0_pass'] for r in current)))
    dump(a.output/'summary.json',dict(rows=allrows,radial=radial,config=cfg,elapsed_seconds=time.monotonic()-started,
        sample_blocks=len(keys),total_blocks=len(refs),full_metric_validated=False,
        note='Selected-block audit only. Full b=0 metric, R support and quadrature convergence required before exact model comparison.'))

if __name__=='__main__':main()
