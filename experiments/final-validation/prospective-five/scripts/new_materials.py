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
ROOT = Path('/home/public/dftcourse3/liwensheng/AutoWannier')
BASE = HERE
OMX = Path('/home/dftcourse/from_suzhou/software/openmx3.9')
ZIP = Path('/home/public1/databkp/taohg/data/C2DB/poscardata.zip')
DOCK = '/home/zhaobh/.uvenv/deeph-1.0.6/bin/dock'
MATS = {'BP':'BP','SiC':'SiC','AlN':'AlN','InTe':'In2Te2','TiS2':'TiS2'}
STANDARD = {'B':'B7.0-s2p2d1','P':'P7.0-s2p2d1f1','Si':'Si7.0-s2p2d1','C':'C6.0-s2p2d1','Al':'Al7.0-s2p2d1','N':'N6.0-s2p2d1','In':'In7.0-s3p2d2','Te':'Te7.0-s3p2d2f1','Ti':'Ti7.0-s3p2d1','S':'S7.0-s2p2d1f1'}
TRANSITION = {'Ti'}
SYMBOL = {5:'B',15:'P',14:'Si',6:'C',13:'Al',7:'N',49:'In',52:'Te',22:'Ti',16:'S'}
FILES = ['hamiltonians_pred.h5', 'overlaps.h5', 'lat.dat', 'rlat.dat',
         'site_positions.dat', 'orbital_types.dat', 'element.dat', 'info.json']
SEEDS = [2026111921, 2026111922, 2026111923]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def vps_rule(el):
    p = OMX/'DFT_DATA19/VPS'/f'{el}_PBE19.vps'; s = p.read_text().replace('ocupied.electrons','occupied.electrons')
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
    assert not (BASE/'dft-registration.json').exists(), 'Refuse replacing registration'
    BASE.mkdir(exist_ok=True)
    rules = {el:vps_rule(el) for el in sorted(STANDARD)}
    manual = HERE.parent/'final-validation-20261123/openmx-standard.html'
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
            candidates=[];excluded_candidates=[]
            for entry in sorted(n for n in z.namelist() if n.startswith('poscardata/POSCAR_'+formula+'-')):
                ident=entry.split('POSCAR_')[1]
                meta=json.loads(z.read('poscardata/structurejson/structure_'+ident+'.json'))
                data=meta[str(meta['ids'][0])]
                nums=decode(data['numbers']); cell=decode(data['cell']); pos=decode(data['positions'])
                assert list(decode(data['pbc']))==[True,True,False]
                assert np.max(abs(cell[:2,2]))<1e-8 and np.linalg.det(cell)>0
                # ASE omits this array when all initial moments use its zero default.
                if 'initial_magmoms' in data and np.max(abs(decode(data['initial_magmoms'])))>=1e-8:
                    excluded_candidates.append(dict(id=ident,reason='nonzero initial magnetic moments'));continue
                a,b = cell[:2]
                if not (np.isclose(np.linalg.norm(a),np.linalg.norm(b),rtol=1e-4) and np.isclose(a@b/np.linalg.norm(a)/np.linalg.norm(b),-.5,atol=1e-4)):
                    excluded_candidates.append(dict(id=ident,reason='not hexagonal primitive cell'));continue
                candidates.append(dict(entry=entry, id=ident, energy_per_atom=float(data['energy']/len(nums)),
                                       sha256=hashlib.sha256(z.read(entry)).hexdigest()))
            if not candidates:
                out['materials'][m]=dict(failed=True,reason='No eligible structure in registered C2DB archive',excluded_candidates=excluded_candidates,candidates=[])
                continue
            choice=min(candidates, key=lambda x:(x['energy_per_atom'],x['id']))
            data=json.loads(z.read('poscardata/structurejson/structure_'+choice['id']+'.json'))['1']
            nums=decode(data['numbers']);cell=decode(data['cell']);pos=decode(data['positions'])
            elements=[SYMBOL[int(n)] for n in nums]
            thickness=float(np.ptp(pos[:,2])); cell[2]=[0,0,max(24.,20.+thickness)]
            pos[:,2] += cell[2,2]/2-(pos[:,2].min()+pos[:,2].max())/2
            excluded=sum(rules[e]['excluded_bands'] for e in elements)
            target=sum(rules[e]['target_bands'] for e in elements)
            raw=BASE/'dft'/m/'raw';raw.mkdir(parents=True,exist_ok=True)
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
            out['materials'][m]=dict(candidates=candidates,excluded_candidates=excluded_candidates,chosen=choice,elements=elements,
                cell_A=cell.tolist(),positions_A=pos.tolist(),vacuum_A=float(cell[2,2]-thickness),
                species=library,excluded_bands=excluded,target_bands=target,
                raw_input=str(raw/'openmx.dat'),raw_input_sha256=sha(raw/'openmx.dat'))
    dump(BASE/'dft-registration.json',out)
    out['preregistration_commit']='39b4002'
    dump(BASE/'dft-registration.json',out)
    print(json.dumps({m:(v.get('chosen'),v.get('excluded_bands'),v.get('target_bands'))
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
"$AW_PYTHON" {HERE}/new_materials.py dft {m}
''')
        ids[m]=subprocess.check_output(['qsub',str(p)],text=True).strip()
        dump(BASE/'dft-submission.json',ids)
    print(json.dumps(ids,indent=2))


if __name__=='__main__':
 if sys.argv[1]=='preregister':preregister()
 elif sys.argv[1]=='dft':dft(sys.argv[2])
 else:raise ValueError(sys.argv[1])
