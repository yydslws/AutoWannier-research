"""Training-grid shell coverage; reads frozen metadata, never runs Wannier optimization."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as la

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluation import AO
from workflow.prepare import TRAIN

# (angular momentum, one-based PAO radial index); ns is radial 2 when
# the same s channel also contains an occupied semicore shell.
MINIMAL = {5: [(0,1),(1,1)], 7: [(0,1),(1,1)],
 16: [(0,1),(1,1)], 34: [(0,1),(1,1)], 52: [(0,1),(1,1)],
 31: [(0,1),(1,1)], 49: [(0,1),(1,1)], 50: [(0,1),(1,1)],
 40: [(0,2),(2,1)], 42: [(0,2),(2,1)], 72: [(0,2),(2,1)],
 74: [(0,1),(2,1)], 78: [(0,1),(2,1)]}
SYMBOL = dict(zip([5,7,16,34,52,31,49,50,40,42,72,74,78],
                 ['B','N','S','Se','Te','Ga','In','Sn','Zr','Mo','Hf','W','Pt']))


def dump(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def shells(ao, pre):
    out = {}; start = 0
    for z, types in zip(np.loadtxt(pre/'element.dat', dtype=int, ndmin=1), ao.types):
        radial = {}
        for l in types:
            radial[l] = radial.get(l,0)+1
            out.setdefault((int(z),l,radial[l]), []).extend(range(start,start+2*l+1))
            start += 2*l+1
    return out


def label(key):
    z,l,r = key
    return f'{SYMBOL[z]} {"spdf"[l]}(r{r})'


def stats(w):
    per_k = w.mean(axis=1); ik = int(per_k.argmin())
    return dict(mean=float(w.mean()), worst_k=float(per_k[ik]),
                worst_k_index_1based=ik+1, worst_k_coordinate=TRAIN[ik].tolist(),
                worst_single_state=float(w.min()))


def calculate(m, meta, base, out):
    pre = Path(meta['inputs']); ao = AO(pre)
    assert not ao.spinful
    groups = shells(ao, pre); keys = list(groups)
    minimal = [k for k in keys if (k[1],k[2]) in MINIMAL[k[0]]]
    ids = sorted(i for k in minimal for i in groups[k])
    offset,n = meta['target_offset'],meta['target_count']
    weights=[]; overlaps=[]; sc=[]; energies=[]
    checks=dict(norm_error=0., eigen_residual=0., H_hermiticity=0., S_hermiticity=0., S_min_eigenvalue=1e100)
    for k in TRAIN:
        phase=np.exp(2j*np.pi*ao.r@k)
        h,s=[np.einsum('r,rij->ij',phase,a) for a in (ao.h,ao.s)]
        for name,a in [('H',h),('S',s)]:
            checks[name+'_hermiticity']=max(checks[name+'_hermiticity'],float(abs(a-a.conj().T).max()))
        h,s=(h+h.conj().T)/2,(s+s.conj().T)/2
        sv,su=la.eigh(s); assert sv.min()>0
        checks['S_min_eigenvalue']=min(checks['S_min_eigenvalue'],float(sv.min()))
        e,c=la.eigh(h,s); c=c[:,offset:offset+n]; et=e[offset:offset+n]
        checks['norm_error']=max(checks['norm_error'],float(abs(c.conj().T@s@c-np.eye(n)).max()))
        checks['eigen_residual']=max(checks['eigen_residual'],float(abs(h@c-(s@c)*et).max()))
        w=abs((su*np.sqrt(sv))@su.conj().T@c)**2
        assert abs(w.sum(axis=0)-1).max()<1e-8
        weights.append(w); overlaps.append(s); sc.append(s@c); energies.append(e)
    weights=np.array(weights); overlaps=np.array(overlaps); sc=np.array(sc)
    assert checks['H_hermiticity']<1e-6 and checks['S_hermiticity']<1e-7
    def actual(selected):
        x=sc[:,selected,:]
        ss=overlaps[:,selected,:][:,:,selected]
        return np.sum(x.conj()*np.linalg.solve(ss,x),axis=1).real
    actual_initial=actual(ids)
    actual_path=[]; actual_rank=[]; selected=list(ids)
    current=actual_initial
    while True:
        actual_path.append(dict(step=len(actual_rank),added_AOs=len(selected)-len(ids),
                               added_shell=None if not actual_rank else label(actual_rank[-1]),**stats(current)))
        remaining=[k for k in keys if k not in minimal and k not in actual_rank]
        if not remaining: break
        # Conditional gain: reproject after every full-shell addition. Raw AO
        # shell weights overlap and cannot be added as independent probabilities.
        proposals=[(float((v:=actual(selected+groups[k])).mean()),k,v) for k in remaining]
        _,winner,current=max(proposals,key=lambda v:(v[0],tuple(-i for i in v[1])))
        actual_rank.append(winner); selected.extend(groups[winner])
    actual_thresholds={}
    for criterion in ['mean','worst_k']:
        actual_thresholds[criterion]={}
        for t in [.99,.995,.999]:
            row=next(r for r in actual_path if r[criterion]>=t-1e-12)
            actual_thresholds[criterion][str(t)]=dict(row,shells=[label(k) for k in actual_rank[:row['step']]])
    # Add entire species/l/radial shells by total missing Lowdin weight.
    ranked=sorted((k for k in keys if k not in minimal),key=lambda k:(-weights[:,groups[k],:].mean(axis=(0,2)).sum(),k))
    trajectory=[]; selected=list(ids)
    for step in range(len(ranked)+1):
        w=weights[:,selected,:].sum(axis=1)
        trajectory.append(dict(step=step, added_shell=None if not step else label(ranked[step-1]),
            added_AOs=len(selected)-len(ids), **stats(w)))
        if step<len(ranked): selected.extend(groups[ranked[step]])
    thresholds={}
    for criterion in ['mean','worst_k']:
        thresholds[criterion]={}
        for t in [.99,.995,.999]:
            row=next(r for r in trajectory if r[criterion]>=t-1e-12)
            added=ranked[:row['step']]
            thresholds[criterion][str(t)]=dict(row, shells=[label(k) for k in added])
    choices=json.loads((base/'choices'/f'{m}.json').read_text())
    validation={}
    for metric,index in choices['choices'].items():
        if index is None: validation[metric]=None; continue
        candidate=meta['candidates'][index]
        validation[metric]=dict(candidate=candidate['id'], extra=candidate['config']['num_wann']-n)
    result=dict(material=m, inputs=str(pre), target_offset=offset,target_count=n,
        minimal_AOs=len(ids), minimal_shells=[label(k) for k in minimal],
        minimal_lowdin=stats(weights[:,ids,:].sum(axis=1)), minimal_original_AO=stats(actual_initial),
        actual_ranking=[label(k) for k in actual_rank],actual_trajectory=actual_path,actual_thresholds=actual_thresholds,
        shell_weights=[dict(shell=label(k),AO_count=len(groups[k]),AO_indices_1based=[i+1 for i in groups[k]],
                            weight=float(weights[:,groups[k],:].sum(axis=1).mean())) for k in keys],
        ranking=[label(k) for k in ranked],trajectory=trajectory,thresholds=thresholds,
        validation=validation, checks=checks,
        input_sha256={f:hashlib.sha256((pre/f).read_bytes()).hexdigest() for f in meta['input_sha256']})
    # Save exact per-state data for independent audits and alternative criteria.
    np.savez_compressed(out/f'{m}-weights.npz',kpoints=TRAIN,lowdin_weights=weights,energies=np.array(energies))
    dump(out/f'{m}.json',result)
    print(m, result['minimal_lowdin'], flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    regpath=args.final_dir/'registration.json'; registration=json.loads(regpath.read_text())
    results=[calculate(m,meta,args.final_dir,args.output) for m,meta in registration['materials'].items()]
    dump(args.output/'results.json',dict(registration_sha256=hashlib.sha256(regpath.read_bytes()).hexdigest(),materials=results))
    rows=[]
    for r in results:
        row=dict(material=r['material'],target_count=r['target_count'],minimal_AOs=r['minimal_AOs'],
                 mean_pct=100*r['minimal_lowdin']['mean'],worst_k_pct=100*r['minimal_lowdin']['worst_k'],
                 actual_mean_pct=100*r['minimal_original_AO']['mean'],actual_worst_k_pct=100*r['minimal_original_AO']['worst_k'])
        for criterion,ts in r['thresholds'].items():
            for t,v in ts.items():
                row[f'{criterion}_{t}_extra']=v['added_AOs'];row[f'{criterion}_{t}_shells']=' + '.join(v['shells'])
        for criterion,ts in r['actual_thresholds'].items():
            for t,v in ts.items():
                row[f'actual_{criterion}_{t}_extra']=v['added_AOs'];row[f'actual_{criterion}_{t}_shells']=' + '.join(v['shells'])
        for metric,v in r['validation'].items(): row[f'validation_{metric}_extra']=None if v is None else v['extra']
        rows.append(row)
    with (args.output/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if __name__=='__main__': main()
