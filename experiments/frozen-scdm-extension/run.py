"""Fixed-rule extension. Selection uses development only; holdout is separate."""
import argparse,hashlib,itertools,json,os,subprocess,sys,time,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
BASE=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
TARGETS={'ZrS2':(4,14),'MoTe2':(16,11),'GaS':(12,16),'MoS2':(6,11),'SnSe2':(5,12)}
FILES='hamiltonians_pred.h5 overlaps.h5 lat.dat rlat.dat site_positions.dat orbital_types.dat element.dat info.json'.split()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs(m):
    if m in ('ZrS2','MoTe2'):return Path(os.environ['AW_DATA'])/'scdm-entanglement/inputs'/m
    if m=='GaS':return Path(os.environ['AW_DATA'])/'meta-agent/inputs/GaS'
    return BASE/'incoming'/m
def validate(m):
    pre=inputs(m);info=json.loads((pre/'info.json').read_text())
    if info.get('isspinful',False):raise ValueError('Expected non-SOC')
    hashes={n:sha(pre/n) for n in FILES}
    receipt=pre/'input-receipt.json'
    if receipt.exists():expected=json.loads(receipt.read_text())['sha256']
    else:
        expected={line.split()[1]:line.split()[0] for line in (pre/'SHA256SUMS').read_text().splitlines()}
    if hashes!=expected:raise ValueError('Input checksum mismatch')
    source=pre/'SOURCE.txt'
    if source.exists():
        expected_source=json.loads((ROOT/'docs/data-locations.json').read_text())[m]
        if source.read_text().strip()!=expected_source:raise ValueError('Wrong source directory')
    elements=np.loadtxt(pre/'element.dat',dtype=int).tolist()
    expected_elements={'ZrS2':[40,16,16],'MoTe2':[42,52,52],'GaS':[31,31,16,16],'MoS2':[42,16,16],'SnSe2':[50,34,34]}[m]
    if sorted(elements)!=sorted(expected_elements):raise ValueError('Wrong elements')
    # Validate every block against AO layout, including S-only keys.
    import h5py
    counts=[sum(2*int(l)+1 for l in s.split()) for s in (pre/'orbital_types.dat').read_text().splitlines()]
    with h5py.File(pre/'hamiltonians_pred.h5') as h,h5py.File(pre/'overlaps.h5') as s:
        if set(h)!=set(s):raise ValueError('H/S key mismatch')
        for key in h:
            ids=json.loads(key);i,j=ids[3]-1,ids[4]-1
            if h[key].shape!=(counts[i],counts[j]) or s[key].shape!=h[key].shape:raise ValueError('AO block shape mismatch')
    dump(BASE/'receipts'/f'{m}.json',dict(material=m,path=str(pre),sha256=hashes,info=info,elements=elements,counts=counts,source=source.read_text().strip() if source.exists() else json.loads(receipt.read_text()).get('source')))
    return pre

def dev_points():return np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()))
def evaluate(m,d,ao=None):
    ao=AO(inputs(m)) if ao is None else ao;o,n=TARGETS[m];q=dev_points()
    result=metrics(ao.bands(q)[:,o:o+n],Model(d).bands(q),ao.ef)
    dump(Path(d)/'development.json',result);return result

def solve(m,cfg,d,limit=600):
    d=Path(d);d.mkdir(parents=True,exist_ok=False);dump(d/'config.json',cfg);t=time.monotonic()
    with (d/'solve.log').open('w') as log:
        try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'sparse_calc_scdm_frozen_band.jl'),
            '--config',str(d/'config.json'),'--deeph_dir',str(inputs(m)),'--scdm_dir',str(d)],stdout=log,stderr=subprocess.STDOUT,timeout=limit).returncode
        except subprocess.TimeoutExpired:rc=124
    receipt=dict(returncode=rc,seconds=time.monotonic()-t);dump(d/'receipt.json',receipt)
    if rc:return None
    r=json.loads((d/'disentangle-report.json').read_text())
    if r['orthonormality_error']>1e-8:raise ValueError('Orthogonality failed')
    if cfg.get('scdm_frozen') and any(a['freeze_projector_error']>1e-8 for a in r['scdm']['frozen']):raise ValueError('Frozen projection failed')
    return r

def select(m):
    validate(m);out=BASE/'selection'/m;out.mkdir(parents=True,exist_ok=False)
    ao=AO(inputs(m));o,n=TARGETS[m];q=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
    e=ao.bands(q);target=e[:,o:o+n];L=float(target.min());U=float(target.max());W=U-L
    cfg=json.loads((ROOT/'experiments/frozen-scdm/configs/ZrS2.json').read_text())
    cfg.update(num_wann=n,fermi_level=ao.ef,semicore_min_bands=o,scdm_exclude_bands=o,common_target_offset=o,common_target_count=n,
        target_orbitals=list(range(1,n+1)),scdm_frozen=False,scdm_basis='lowdin',scdm_anchor='optimal',use_MLWF=False)
    rows=[]
    for i,(a,b) in enumerate(itertools.product([-.1,0.,.1],[.05,.1,.2])):
        c=dict(cfg,scdm_mu=U+a*W,scdm_sigma=b*W);rows.append(dict(id=f'candidate-{i}',config=c))
    dump(out/'registered-grid.json',dict(L_eV=L,U_eV=U,W_eV=W,candidates=rows))
    successful=[]
    for row in rows:
        d=out/row['id'];r=solve(m,row['config'],d)
        if r is not None:
            row['metrics']=evaluate(m,d,ao);successful.append(row)
        else:row['failed']=True
        dump(out/'progress.json',rows)
    if not successful:raise ValueError('All candidates failed')
    winner=min(successful,key=lambda r:r['metrics']['all_target']['RMS_meV'])
    dump(BASE/'fixed-configs'/f'{m}.json',winner['config']);dump(out/'winner.json',winner)

def compare(m):
    validate(m)
    p=ROOT/'experiments/frozen-scdm/configs'/f'{m}.json' if m in ('ZrS2','MoTe2') else BASE/'fixed-configs'/f'{m}.json'
    cfg=json.loads(p.read_text());ao=AO(inputs(m));rows=[]
    for arm in ('direct','frozen','frozen-reselect'):
        d=BASE/'runs'/m/arm
        c=dict(cfg,scdm_frozen=arm!='direct',scdm_frozen_halfwidth=2.,use_MLWF=False,scdm_frozen_gauge='reselect' if arm=='frozen-reselect' else 'legacy')
        r=solve(m,c,d)
        if r is None:raise ValueError('Fixed arm failed: '+arm)
        rows.append(dict(arm=arm,metrics=evaluate(m,d,ao),report=r));dump(BASE/'runs'/m/'development-results.json',rows)

def mlwf(m,gauge):
    validate(m);path=BASE/'runs'/m/gauge;cfg=json.loads((path/'config.json').read_text());ao=AO(inputs(m));rows=[]
    for seed in range(2026111941,2026111944):
        d=BASE/'mlwf'/m/str(seed);c=dict(cfg,use_MLWF=True,mlwf_initial_global_seed=seed,mlwf_seconds=600.,mlwf_iterations=10000000,mlwf_g_tol=1e-6,mlwf_f_tol=0.,mlwf_backend='native')
        r=solve(m,c,d,900)
        if r is None:rows.append(dict(seed=seed,failed=True));dump(BASE/'mlwf'/m/'progress.json',rows);break
        rows.append(dict(seed=seed,metrics=evaluate(m,d,ao),report=r));dump(BASE/'mlwf'/m/'progress.json',rows)
        if not np.isfinite(r['Omega']) or r['Omega']<0 or r['MLWF_projected_gradient_inf']>1e3:
            dump(BASE/'mlwf'/m/'stopped.json',dict(reason='Negative spread, nonfinite value or gradient > 1e3',seed=seed));break
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','compare','mlwf']);p.add_argument('material',choices=TARGETS);p.add_argument('--gauge',default='frozen',choices=['frozen','frozen-reselect']);a=p.parse_args()
    {'select':select,'compare':compare,'mlwf':lambda m:mlwf(m,a.gauge)}[a.phase](a.material)
