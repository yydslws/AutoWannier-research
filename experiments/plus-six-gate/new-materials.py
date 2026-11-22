"""Fixed seven-material prospective experiment. No error-based input selection."""
from pathlib import Path
import concurrent.futures
import hashlib
import html
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = Path(os.environ['AW_DATA'])/'plus-six-gate-seven-20261122'
OMX = Path('/home/dftcourse/from_suzhou/software/openmx3.9')
ZIP = Path('/home/public1/databkp/taohg/data/C2DB/poscardata.zip')
DOCK = '/home/zhaobh/.uvenv/deeph-1.0.6/bin/dock'
MATS = {'ZrSe2': 'ZrSe2', 'HfS2': 'HfS2', 'GaSe': 'Ga2Se2',
        'InSe': 'In2Se2', 'SnS2': 'SnS2', 'WSe2': 'WSe2', 'hBN': 'BN'}
STANDARD = {'Zr': 'Zr7.0-s3p2d2', 'Hf': 'Hf9.0-s3p2d2f1',
            'Ga': 'Ga7.0-s3p2d2', 'In': 'In7.0-s3p2d2', 'Sn': 'Sn7.0-s3p2d2',
            'W': 'W7.0-s3p2d2f1', 'S': 'S7.0-s2p2d1f1',
            'Se': 'Se7.0-s3p2d2', 'B': 'B7.0-s2p2d1', 'N': 'N6.0-s2p2d1'}
TRANSITION = {'Zr', 'Hf', 'W', 'Mo'}
SYMBOL = {5:'B', 7:'N', 16:'S', 31:'Ga', 34:'Se', 40:'Zr', 42:'Mo',
          49:'In', 50:'Sn', 52:'Te', 72:'Hf', 74:'W'}
FILES = ['hamiltonians_pred.h5', 'overlaps.h5', 'lat.dat', 'rlat.dat',
         'site_positions.dat', 'orbital_types.dat', 'element.dat', 'info.json']
SEEDS = [2026111921, 2026111922, 2026111923]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def vps_rule(el):
    p = OMX/'DFT_DATA19/VPS'/f'{el}_PBE19.vps'; s = p.read_text()
    def block(name):
        return re.search(r'<'+name+r'\s*\n(.*?)'+name+r'>', s, re.S)[1]
    occ = {}
    for line in block('occupied.electrons').splitlines():
        t = line.split()
        if t:
            for l, x in enumerate(t[1:]):
                if float(x)>0: occ[int(t[0]), l] = float(x)
    projectors = {(int(t[1]), int(t[2])) for line in block('pseudo.NandL').splitlines()
                  if len(t:=line.split())>=3}
    val = {k: v for k,v in occ.items() if k in projectors}
    ne = float(re.search(r'valence.electron\s+([\d.]+)', s)[1])
    assert sum(val.values()) == ne, (el, val, ne)
    n = max(n for (n,l) in val if l==0)
    minimal = {(n-1,2), (n,0)} if el in TRANSITION else {(n,0), (n,1)}
    semi = {k:v for k,v in val.items() if k not in minimal}
    assert all(v==2*(2*l+1) for (n,l),v in semi.items()), (el, semi)
    fmt = lambda k: str(k[0])+'spdf'[k[1]]
    return dict(vps=str(p), sha256=sha(p), valence_electrons=ne,
                valence_occupation={fmt(k):v for k,v in sorted(val.items())},
                minimal_shells=[fmt(k) for k in sorted(minimal)],
                semicore_shells=[fmt(k) for k in sorted(semi)],
                excluded_bands=sum(2*l+1 for n,l in semi),
                target_bands=sum(2*l+1 for n,l in minimal))


def decode(a):
    if '__ndarray__' in a:
        shape, dtype, values = a['__ndarray__']; return np.array(values, dtype=dtype).reshape(shape)
    return decode(a['array'])


def preregister():
    assert not BASE.exists(), 'Refuse replacing registration'
    BASE.mkdir()
    rules = {el:vps_rule(el) for el in sorted(set(STANDARD)|{'Mo','Te'})}
    manual = HERE/'openmx-standard-source.html'
    text = re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', manual.read_text())))
    for el,basis in STANDARD.items():
        match=re.search(el+r'_PBE19\s+[\d.]+\s+(\S+)\s+(\S+)\s+(\S+)', text)
        assert match and match[2] == basis, (el, match.groups() if match else None)
    shutil.copyfile(manual, BASE/'openmx-standard.html')
    out = dict(materials={}, rules=rules, fixed_materials=list(MATS),
               seeds=SEEDS, c2db_zip=str(ZIP), c2db_sha256=sha(ZIP),
               standard_source='https://www.openmx-square.org/openmx_man3.9/node27.html',
               standard_source_sha256=sha(manual), solver_base_commit=subprocess.check_output(
                   ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    with zipfile.ZipFile(ZIP) as z:
        for m,formula in MATS.items():
            candidates=[]
            for entry in sorted(n for n in z.namelist() if n.startswith('poscardata/POSCAR_'+formula+'-')):
                ident=entry.split('POSCAR_')[1]
                meta=json.loads(z.read('poscardata/structurejson/structure_'+ident+'.json'))
                data=meta[str(meta['ids'][0])]
                nums=decode(data['numbers']); cell=decode(data['cell']); pos=decode(data['positions'])
                assert list(decode(data['pbc']))==[True,True,False]
                assert np.max(abs(cell[:2,2]))<1e-8 and np.linalg.det(cell)>0
                # ASE omits this array when all initial moments use its zero default.
                if 'initial_magmoms' in data:
                    assert np.max(abs(decode(data['initial_magmoms'])))<1e-8
                candidates.append(dict(entry=entry, id=ident, energy_per_atom=float(data['energy']/len(nums)),
                                       sha256=hashlib.sha256(z.read(entry)).hexdigest()))
            choice=min(candidates, key=lambda x:(x['energy_per_atom'],x['id']))
            data=json.loads(z.read('poscardata/structurejson/structure_'+choice['id']+'.json'))['1']
            nums=decode(data['numbers']);cell=decode(data['cell']);pos=decode(data['positions'])
            elements=[SYMBOL[int(n)] for n in nums]
            thickness=float(np.ptp(pos[:,2])); cell[2]=[0,0,max(24.,20.+thickness)]
            pos[:,2] += cell[2,2]/2-(pos[:,2].min()+pos[:,2].max())/2
            excluded=sum(rules[e]['excluded_bands'] for e in elements)
            target=sum(rules[e]['target_bands'] for e in elements)
            raw=BASE/'dft'/m/'raw';raw.mkdir(parents=True)
            (raw/'C2DB.POSCAR').write_bytes(z.read(choice['entry']))
            species=list(dict.fromkeys(elements))
            lines=['System.CurrrentDirectory ./','System.Name openmx',f'DATA.PATH {OMX}/DFT_DATA19',
                   'level.of.stdout 1','level.of.fileout 1',f'Species.Number {len(species)}',
                   '<Definition.of.Atomic.Species']
            lines += [f'{e} {STANDARD[e]} {e}_PBE19' for e in species]
            lines += ['Definition.of.Atomic.Species>',f'Atoms.Number {len(elements)}',
                      'Atoms.SpeciesAndCoordinates.Unit Ang','<Atoms.SpeciesAndCoordinates']
            for i,(e,r) in enumerate(zip(elements,pos),1):
                pop=rules[e]['valence_electrons']/2
                lines.append(f'{i} {e} '+ ' '.join(f'{v:.14f}' for v in r)+f' {pop} {pop}')
            lines += ['Atoms.SpeciesAndCoordinates>','Atoms.UnitVectors.Unit Ang','<Atoms.UnitVectors']
            lines += [' '.join(f'{v:.14f}' for v in row) for row in cell]
            lines += ['Atoms.UnitVectors>','scf.XcType GGA-PBE','scf.SpinPolarization off',
                      'scf.SpinOrbit.Coupling off','scf.ElectronicTemperature 300.0',
                      'scf.energycutoff 400.0','scf.maxIter 300','scf.EigenvalueSolver band',
                      'scf.Kgrid 12 12 1','scf.Mixing.Type rmm-diisk','scf.Init.Mixing.Weight 0.1',
                      'scf.Min.Mixing.Weight 0.001','scf.Max.Mixing.Weight 0.3','scf.Mixing.History 10',
                      'scf.Mixing.StartPulay 8','scf.criterion 1.0e-8','scf.lapack.dste dstevx',
                      'MD.Type nomd','MD.maxIter 1','HS.fileout on','HS.fileout.version 3','Band.dispersion off']
            (raw/'openmx.dat').write_text('\n'.join(lines)+'\n')
            library={}
            for e in species:
                pao=OMX/'DFT_DATA19/PAO'/(STANDARD[e].split('-')[0]+'.pao')
                assert pao.exists()
                library[e]=dict(basis=STANDARD[e],pao=str(pao),pao_sha256=sha(pao),**rules[e])
            out['materials'][m]=dict(candidates=candidates,chosen=choice,elements=elements,
                cell_A=cell.tolist(),positions_A=pos.tolist(),vacuum_A=float(cell[2,2]-thickness),
                species=library,excluded_bands=excluded,target_bands=target,
                raw_input=str(raw/'openmx.dat'),raw_input_sha256=sha(raw/'openmx.dat'))
    old={'ZrS2':['Zr','S','S'], 'SnSe2':['Sn','Se','Se'], 'GaS':['Ga','Ga','S','S'],
         'MoS2':['Mo','S','S'], 'MoTe2':['Mo','Te','Te']}
    original={'ZrS2':(4,14), 'SnSe2':(5,12),'GaS':(12,16),'MoS2':(6,11),'MoTe2':(16,11)}
    out['old_material_rule_check']={m:dict(new_excluded=sum(rules[e]['excluded_bands'] for e in els),
        new_target=sum(rules[e]['target_bands'] for e in els),old_excluded=original[m][0],
        old_target=original[m][1],old_results_unchanged=True) for m,els in old.items()}
    dump(BASE/'dft-registration.json',out)
    dump(HERE/'seven-material-dft-registration.json',out)
    print(json.dumps({m:(v['chosen']['id'],v['excluded_bands'],v['target_bands'])
                      for m,v in out['materials'].items()},indent=2))


def dft(m):
    reg=json.loads((BASE/'dft-registration.json').read_text());meta=reg['materials'][m]
    p=Path(meta['raw_input']).parent; assert sha(p/'openmx.dat')==meta['raw_input_sha256']
    result=BASE/'dft'/m/'result.json';assert not result.exists()
    r=dict(material=m,failed=True,phase='scf');t=time.monotonic()
    try:
        with (p/'scf.log').open('w') as log:
            rc=subprocess.run([str(OMX/'bin/openmx'),'openmx.dat','-nt','4'],cwd=p,
                env=dict(os.environ,OMP_NUM_THREADS='4',I_MPI_FABRICS='shm'),
                stdout=log,stderr=subprocess.STDOUT,timeout=7200).returncode
        text=(p/'scf.log').read_text();norms=re.findall(r'NormRD\s*=\s*([\d.Ee+\-]+)',text)
        r.update(returncode=rc,scf_last_normRD=float(norms[-1]) if norms else None,
                 scf_iterations=len(norms))
        assert rc==0 and 'The calculation was normally finished.' in text, 'SCF execution failed'
        assert norms and float(norms[-1])<1e-8, 'SCF did not converge; no parameter retry'
        r['phase']='preprocess'
        for name,args in [('convert-new',[DOCK,'convert','openmx','to-deeph',str(p),
                 str(p.parent/'deeph-new'),'-t','-1','-j','1']),
                 ('convert-legacy',[DOCK,'convert','deeph','downgrade',str(p.parent/'deeph-new'),
                 str(p.parent/'preprocessed'),'-t','-1','-j','1'])]:
            with (p.parent/(name+'.log')).open('w') as log:
                subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
        pre=p.parent/'preprocessed';shutil.copyfile(pre/'hamiltonians.h5',pre/'hamiltonians_pred.h5')
        assert all((pre/f).exists() for f in FILES)
        r.update(failed=False,inputs=str(pre),input_sha256={f:sha(pre/f) for f in FILES},
                 raw_output_sha256={f:sha(p/f) for f in ['openmx.out','openmx.scfout','scf.log']})
    except Exception as e:
        r['error']=str(e)
    r['seconds']=time.monotonic()-t;dump(result,r);print(json.dumps(r),flush=True)


def submit_dft():
    ids={}
    assert not (BASE/'dft-submission.json').exists()
    for i,m in enumerate(MATS):
        p=BASE/f'dft-{m}.pbs'
        p.write_text(f'''#!/bin/bash
#PBS -N gate-dft-{i}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=02:15:00
#PBS -j oe
#PBS -o {BASE}/dft-{m}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" {HERE}/new-materials.py dft {m}
''')
        ids[m]=subprocess.check_output(['qsub',str(p)],text=True).strip()
        dump(BASE/'dft-submission.json',ids)
    print(json.dumps(ids,indent=2))


def prepare_models():
    import scipy.linalg as la
    import h5py
    sys.path.insert(0,str(ROOT/'tools'))
    from evaluation import AO
    assert not (BASE/'registration.json').exists(), 'Refuse replacing model registration'
    source=json.loads((BASE/'dft-registration.json').read_text())
    reg=dict(materials={},jobs={},original_solver=str(BASE/'code'),seeds=SEEDS,
             point_file=str(HERE/'holdout-kpoints.json'),point_sha256=sha(HERE/'holdout-kpoints.json'),
             dft_registration_sha256=sha(BASE/'dft-registration.json'))
    q=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
    for m,meta in source['materials'].items():
        dftresult=json.loads((BASE/'dft'/m/'result.json').read_text())
        mat=dict(dft=dftresult,excluded_bands=meta['excluded_bands'],target_bands=meta['target_bands'],
                 eligible=False)
        reg['materials'][m]=mat
        if dftresult['failed']:mat['failure']='DFT/preprocessing failed';continue
        pre=Path(dftresult['inputs']);mat.update(inputs=str(pre),input_sha256=dftresult['input_sha256'])
        ao=AO(pre);o=meta['excluded_bands'];n=meta['target_bands'];full=list(range(1,len(ao.h[0])+1))
        shell={};index=1
        for el,tt in zip(np.loadtxt(pre/'element.dat',dtype=int,ndmin=1),ao.types):
            radial={}
            for l in tt:
                radial[l]=radial.get(l,0)+1;key=f'Z{el}-l{l}-r{radial[l]}'
                shell.setdefault(key,[]).extend(range(index,index+2*l+1));index+=2*l+1
        en=[];proj=np.zeros((len(shell),len(full)));mins=1e100;herr=0.;serr=0.
        for k in q:
            phase=np.exp(2j*np.pi*ao.r@k);h=np.einsum('r,rij->ij',phase,ao.h);s=np.einsum('r,rij->ij',phase,ao.s)
            herr=max(herr,float(np.max(abs(h-h.conj().T))));serr=max(serr,float(np.max(abs(s-s.conj().T))))
            h=(h+h.conj().T)/2;s=(s+s.conj().T)/2;sv,su=la.eigh(s);mins=min(mins,float(sv.min()))
            assert sv.min()>0, f'{m}: S not positive definite'
            e,c=la.eigh(h,s);en.append(e);w=abs((su*np.sqrt(sv))@su.conj().T@c)**2
            assert np.max(abs(w.sum(axis=0)-1))<1e-8
            for j,ids in enumerate(shell.values()):proj[j]+=w[np.array(ids)-1].sum(axis=0)
        en=np.array(en);proj/=len(q)
        mat['input_validation']=dict(S_min_eigenvalue=mins,H_hermiticity_eV=herr,S_hermiticity=serr)
        assert herr<1e-6 and serr<1e-7
        assert o+n<=len(full)
        gap=float(en[:,o].min()-en[:,o-1].max()) if o else None
        direct=float(np.min(en[:,o]-en[:,o-1])) if o else None
        mat['semicore_boundary']=dict(global_gap_eV=gap,min_direct_gap_eV=direct,
                                    passed=o==0 or gap>1e-6,not_applicable=o==0)
        if o and gap<=1e-6:
            mat['failure']='No global semicore/target gap under preregistered rule';continue
        L=float(en[:,o:o+n].min());U=float(en[:,o:o+n].max());W=U-L
        removed=[];character=[]
        for (key,ids),w in zip(shell.items(),proj):
            ratio=float(w[:o].sum()/w.sum());drop=ratio>.5
            character.append(dict(shell=key,AO_columns=ids,excluded_fraction=ratio,removed=drop,
                excluded_sum=float(w[:o].sum()),target_sum=float(w[o:o+n].sum()),
                above_sum=float(w[o+n:].sum()),target_per_band=w[o:o+n].tolist()))
            if drop:removed.append(key)
        pool=sorted(set(full)-{i for key in removed for i in shell[key]});upper=3.6;trajectory=[]
        while True:
            cnt=((en>=L-.1)&(en<=ao.ef+upper)).sum(axis=1)
            trajectory.append(dict(upper_relative_eV=upper,min_count=int(cnt.min()),max_count=int(cnt.max())))
            if cnt.max()<=n+6:break
            upper=3.6-.2*len(trajectory)
            assert ao.ef+upper>L-.1, 'No B frozen window'
        a=dict(calc_job='scdm_entanglement',kmesh=[16,16,1],num_wann=n,target_orbitals=full,
            fermi_level=ao.ef,overlap_mode='midpoint',methods={'scdm_entanglement':True},
            scdm_entanglement='erfc',scdm_basis='lowdin',scdm_anchor='optimal',scdm_exclude_bands=o,
            scdm_mu=U,scdm_sigma=.1*W,scdm_frozen=True,scdm_frozen_prefix=0,
            scdm_frozen_gauge='legacy',scdm_column_pool=full,scdm_frozen_bounds=[-2.,2.],
            use_MLWF=True,mlwf_backend='native',spread_form='log',mlwf_seconds=600.,
            mlwf_iterations=10000000,mlwf_g_tol=1e-6,mlwf_f_tol=0.,mlwf_restarts=0,
            common_target_offset=o,common_target_count=n)
        b=dict(a,num_wann=n+6,target_orbitals=pool,scdm_column_pool=pool,
               scdm_mu=U+.05*W,scdm_sigma=.2*W,scdm_frozen_bounds=[L-.1-ao.ef,upper])
        mat.update(eligible=True,L_eV=L,U_eV=U,W_eV=W,fermi_eV=ao.ef,shells=shell,
            shell_projection=character,removed_shells=removed,upper_adjustment=trajectory,
            final_upper_relative_eV=upper,final_upper_absolute_eV=ao.ef+upper,
            B_frozen_counts_each_k=cnt.tolist(),configs={'A':a,'B':b})
        for arm,cfg in [('A',a),('B',b)]:
            for seed in SEEDS:
                key=f'{m}/{arm}/{seed}'
                reg['jobs'][key]=dict(material=m,arm=arm,cohort='prospective-seven',form='log',
                    seed=seed,mesh=16,group=m+'-'+arm,config=dict(cfg,mlwf_initial_global_seed=seed))
        with h5py.File(pre/'cache-source.h5','w') as f:
            f['H']=ao.h;f['S']=ao.s;f['R']=ao.r
        with (pre/'cache.log').open('w') as log:
            subprocess.run([os.environ['AW_JULIA'],'--project='+str(BASE/'code'),
                str(HERE/'make-cache.jl'),str(pre)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        mat['cache_sha256']=sha(pre/'sparse_matrix.jld')
        print('prepared',m,'gap',gap,'N',n,flush=True)
    for f in ['solve.jl','log-objective.jl']:
        shutil.copyfile(ROOT/'experiments/spread-form-formal'/f,BASE/f)
    dump(BASE/'registration.json',reg)
    print('registered',len(reg['jobs']),'runs',flush=True)


def submit_models():
    reg=json.loads((BASE/'registration.json').read_text());ids={};groups={}
    assert not (BASE/'submission.json').exists()
    # Six independent single-threaded A/B endpoints share one allocated node.
    for key,j in reg['jobs'].items():groups.setdefault(j['material'],[]).append(key)
    for i,(group,keys) in enumerate(groups.items()):
        commands=[]
        for key in keys:
            log=key.replace('/','-')
            commands.append(f'timeout 2700 "$AW_JULIA" --project={BASE}/code {BASE}/solve.jl {key} > {BASE}/{log}.log 2>&1 &\npids+=("$!")')
        p=BASE/f'{group}.pbs'
        p.write_text(f'''#!/bin/bash
#PBS -N gate-mlwf-{i}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:50:00
#PBS -j oe
#PBS -o {BASE}/{group}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
pids=()
'''+ '\n'.join(commands)+'\nstatus=0\nfor pid in "${pids[@]}"; do wait "$pid" || status=1; done\nexit "$status"\n')
        ids[group]=subprocess.check_output(['qsub',str(p)],text=True).strip();dump(BASE/'submission.json',ids)
    print(json.dumps(ids,indent=2))


if __name__=='__main__':
    if sys.argv[1]=='preregister': preregister()
    elif sys.argv[1]=='dft': dft(sys.argv[2])
    elif sys.argv[1]=='submit-dft': submit_dft()
    elif sys.argv[1]=='prepare-models': prepare_models()
    elif sys.argv[1]=='submit-models': submit_models()
    else: raise ValueError(sys.argv[1])
