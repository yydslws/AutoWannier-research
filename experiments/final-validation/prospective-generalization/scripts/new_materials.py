"""Fixed 18-material prospective generalization batch (frozen L6 vs L7-Full).

Structure source, DFT recipe, auto-target rule, and L6/L7-Full hyperparameters are
registered before any calculation. Materials absent from the registered C2DB archive
are recorded transparently as structure failures without manual construction or replacement.
"""
from pathlib import Path
import collections
import datetime
import hashlib
import html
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
MANUAL = HERE.parent / 'projectability-prospective-third-20261125/openmx-standard.html'
SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe '
           'Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn '
           'Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W '
           'Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn').split()
D_BLOCK = set(range(21, 31)) | set(range(39, 49)) | {57} | set(range(72, 81))

# Exact frozen L7-Full global hyperparameters from thesis-7layer-ablation/preregistration-freeze.json.
L7_GLOBAL_SUBSPACE_OPT = {
    'subspace_opt_mode': 'joint_manifold',
    'subspace_opt_optimizer': 'cg',
    'subspace_opt_lambda': 100.0,
    'subspace_opt_prox': 0.5,
    'subspace_opt_outer_pad_eV': 25.0,
    'subspace_opt_require_extra_capacity': True,
    'subspace_opt_min_omega_i_per_wann': 0.6,
    'subspace_opt_freeze_targets_when_extra': True,
    'subspace_opt_iters': 6000,
    'subspace_opt_seconds': 1800.0,
    'subspace_opt_post_mlwf': True,
    'subspace_opt_post_mlwf_iters': 5000,
    'subspace_opt_post_mlwf_seconds': 600.0,
}

# Confirmed 18-material list (user confirmed 2026-11-30).
# key -> (display_formula, reduced_composition, layers, chemical_family, expected_difficulty)
MATS = {
    'graphene': ('C (graphene)', {'C': 1}, 1, 'Xene (C)', 'medium'),
    'phosphorene': ('alpha-P (phosphorene)', {'P': 1}, 1, 'Group-V elemental', 'medium'),
    'h-SiC': ('h-SiC', {'Si': 1, 'C': 1}, 1, 'IV-IV carbide', 'medium'),
    'C3N': ('C3N', {'C': 3, 'N': 1}, 1, 'Metal-free C-N framework', 'medium'),
    'Ti2CO2': ('Ti2CO2', {'Ti': 2, 'C': 1, 'O': 2}, 1, 'MXene (semiconductor)', 'high'),
    'Nb2CO2': ('Nb2CO2', {'Nb': 2, 'C': 1, 'O': 2}, 1, 'MXene (metal)', 'high'),
    'TiSi2N4': ('TiSi2N4', {'Ti': 1, 'Si': 2, 'N': 4}, 1, 'MA2Z4', 'high'),
    'Cu2Si': ('Cu2Si', {'Cu': 2, 'Si': 1}, 1, '2D silicide (metal)', 'high'),
    'Ti2B2': ('Ti2B2', {'Ti': 1, 'B': 1}, 1, 'MBene (metal)', 'high'),
    'ZnO': ('ZnO', {'Zn': 1, 'O': 1}, 1, 'II-VI oxide', 'high'),
    'MgOH2': ('Mg(OH)2', {'Mg': 1, 'O': 2, 'H': 2}, 1, '2D hydroxide', 'medium'),
    'TiO2': ('TiO2', {'Ti': 1, 'O': 2}, 1, 'Transition-metal oxide', 'high'),
    'MgCl2': ('1T-MgCl2', {'Mg': 1, 'Cl': 2}, 1, 'Alkaline-earth dihalide', 'low'),
    'ZrNCl': ('beta-ZrNCl', {'Zr': 1, 'N': 1, 'Cl': 1}, 1, 'MNX nitride halide', 'high'),
    'ZnPS3': ('ZnPS3', {'Zn': 1, 'P': 1, 'S': 3}, 1, 'MPX3 thiophosphate', 'high'),
    'AB-bilayer-graphene': ('AB-bilayer graphene', {'C': 1}, 2, 'vdW bilayer', 'medium'),
    'Sb2S3': ('Sb2S3', {'Sb': 2, 'S': 3}, 1, 'V-VI chalcogenide', 'medium'),
    'GeS': ('alpha-GeS', {'Ge': 1, 'S': 1}, 1, 'IV-VI monochalcogenide', 'low'),
}

FILES = ['hamiltonians_pred.h5', 'overlaps.h5', 'lat.dat', 'rlat.dat',
         'site_positions.dat', 'orbital_types.dat', 'element.dat', 'info.json']
DEVELOPMENT_SEED = 2026113003
HOLDOUT_SEED = 202611301003


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def standard_basis():
    """Standard basis per element from the OpenMX 3.9 table. Where hard (H) and soft (S)
    pseudopotentials exist, the hard one (semicore included) is registered."""
    text = re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', MANUAL.read_text())))
    els = sorted({e for _, comp, *_ in MATS.values() for e in comp})
    out = {}
    for el in els:
        rows = re.findall(r'\b(' + el + r'_PBE19[HS]?)\s+[\d.]+\s+(\S+)\s+(\S+)\s+(\S+)', text)
        assert rows, el
        rows = {r[0]: r for r in rows}
        row = rows.get(el + '_PBE19') or rows.get(el + '_PBE19H')
        assert row, (el, list(rows))
        out[el] = dict(vps=row[0], basis=row[2])
    return out


def vps_rule(el, vps):
    p = OMX / 'DFT_DATA19/VPS' / f'{vps}.vps'
    s = p.read_text().replace('ocupied.electrons', 'occupied.electrons')
    def block(name):
        return re.search(r'<' + name + r'\s*\n(.*?)' + name + r'>', s, re.S)[1]
    occ = {}
    for line in block('occupied.electrons').splitlines():
        t = line.split()
        if t:
            for l, x in enumerate(t[1:]):
                if float(x) > 0:
                    occ[int(t[0]), l] = float(x)
    projectors = {(int(t[1]), int(t[2])) for line in block('pseudo.NandL').splitlines()
                  if len(t := line.split()) >= 3}
    val = {k: v for k, v in occ.items() if k in projectors}
    ne = float(re.search(r'valence.electron\s+([\d.]+)', s)[1])
    assert abs(sum(val.values()) - ne) < 1e-8, (el, val, ne)
    n = max(n for (n, l) in val if l == 0)
    transition = SYMBOLS.index(el) + 1 in D_BLOCK
    minimal = {(n - 1, 2), (n, 0)} if transition else {(n, 0), (n, 1)}
    semi = {k: v for k, v in val.items() if k not in minimal}
    assert all(v == 2 * (2 * l + 1) for (n, l), v in semi.items()), (el, semi)
    fmt = lambda k: str(k[0]) + 'spdf'[k[1]]
    return dict(vps=str(p), sha256=sha(p), valence_electrons=ne, transition_metal=transition,
                valence_occupation={fmt(k): v for k, v in sorted(val.items())},
                minimal_shells=[fmt(k) for k in sorted(minimal)],
                semicore_shells=[fmt(k) for k in sorted(semi)],
                excluded_bands=sum(2 * l + 1 for n, l in semi))


def decode(a):
    if '__ndarray__' in a:
        shape, dtype, values = a['__ndarray__']
        return np.array(values, dtype=dtype).reshape(shape)
    return decode(a['array'])


def reduced(nums):
    c = collections.Counter(SYMBOLS[int(n) - 1] for n in nums)
    g = int(np.gcd.reduce(list(c.values())))
    return {e: v // g for e, v in c.items()}


def preregister():
    assert not (BASE / 'dft-registration.json').exists(), 'Refuse replacing registration'
    BASE.mkdir(exist_ok=True)
    standard = standard_basis()
    rules = {el: vps_rule(el, standard[el]['vps']) for el in sorted(standard)}
    shutil.copyfile(MANUAL, BASE / 'openmx-standard.html')
    src_meta = json.loads((BASE / 'source-commit.json').read_text())
    out = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        materials={}, rules=rules, standard_basis=standard,
        fixed_materials=list(MATS),
        arms={'l6': 'autowannier.py select --capacity-policy final (target.auto=true, no subspace_opt)',
              'l7': 'autowannier.py select --capacity-policy final (target.auto=true, frozen L7-Full global_subspace_opt)'},
        l7_global_subspace_opt=L7_GLOBAL_SUBSPACE_OPT,
        selection_rule=('reduced composition equal; pbc=(T,T,F); zero initial magnetic moments; '
                        'any 2D Bravais lattice (left-handed cells relabelled by swapping a,b); '
                        'minimum C2DB energy per atom, ties by id; no relaxation; no manual construction'),
        confirmation_seeds='workflow.selection.SEEDS of frozen source snapshot',
        c2db_zip=str(ZIP), c2db_sha256=sha(ZIP),
        standard_source='https://www.openmx-square.org/openmx_man3.9/node27.html',
        standard_source_sha256=sha(MANUAL),
        solver_base_commit=src_meta['commit'],
    )
    with zipfile.ZipFile(ZIP) as z:
        entries = sorted(n for n in z.namelist() if n.startswith('poscardata/POSCAR_'))
        for m, (formula, comp, layers, family, diff) in MATS.items():
            meta_info = dict(formula=formula, chemical_family=family, expected_difficulty=diff)
            if layers != 1:
                out['materials'][m] = dict(**meta_info, failed=True, candidates=[], excluded_candidates=[],
                    reason='Registered C2DB archive holds monolayers only; no bilayer structure')
                continue
            candidates = []; excluded_candidates = []
            for entry in entries:
                ident = entry.split('POSCAR_')[1]
                name = ident.rsplit('-', 1)[0]
                if set(re.findall('[A-Z][a-z]?', name)) != set(comp):
                    continue
                meta = json.loads(z.read('poscardata/structurejson/structure_' + ident + '.json'))
                data = meta[str(meta['ids'][0])]
                nums = decode(data['numbers']); cell = decode(data['cell'])
                if reduced(nums) != comp:
                    continue
                if list(decode(data['pbc'])) != [True, True, False] or np.max(abs(cell[:2, 2])) >= 1e-8 \
                        or abs(np.linalg.det(cell)) < 1e-8:
                    excluded_candidates.append(dict(id=ident, reason='not a z-aligned 2D cell')); continue
                if 'initial_magmoms' in data and np.max(abs(decode(data['initial_magmoms']))) >= 1e-8:
                    excluded_candidates.append(dict(id=ident, reason='nonzero initial magnetic moments')); continue
                candidates.append(dict(entry=entry, id=ident, natoms=int(len(nums)),
                                       energy_per_atom=float(data['energy'] / len(nums)),
                                       sha256=hashlib.sha256(z.read(entry)).hexdigest()))
            if not candidates:
                out['materials'][m] = dict(**meta_info, failed=True,
                    reason='No eligible structure in registered C2DB archive',
                    excluded_candidates=excluded_candidates, candidates=[])
                continue
            choice = min(candidates, key=lambda x: (x['energy_per_atom'], x['id']))
            meta = json.loads(z.read('poscardata/structurejson/structure_' + choice['id'] + '.json'))
            data = meta[str(meta['ids'][0])]
            nums = decode(data['numbers']); cell = decode(data['cell']).copy(); pos = decode(data['positions']).copy()
            elements = [SYMBOLS[int(n) - 1] for n in nums]
            swapped = bool(np.linalg.det(cell) < 0)
            if swapped:
                cell[[0, 1]] = cell[[1, 0]]
            assert np.linalg.det(cell) > 0
            thickness = float(np.ptp(pos[:, 2])); cell[2] = [0, 0, max(24., 20. + thickness)]
            pos[:, 2] += cell[2, 2] / 2 - (pos[:, 2].min() + pos[:, 2].max()) / 2
            excluded = sum(rules[e]['excluded_bands'] for e in elements)
            raw = BASE / 'dft' / m / 'raw'; raw.mkdir(parents=True, exist_ok=True)
            (raw / 'C2DB.POSCAR').write_bytes(z.read(choice['entry']))
            species = list(dict.fromkeys(elements))
            lines = ['System.CurrrentDirectory ./', 'System.Name openmx', f'DATA.PATH {OMX}/DFT_DATA19',
                     'level.of.stdout 1', 'level.of.fileout 1', f'Species.Number {len(species)}',
                     '<Definition.of.Atomic.Species']
            lines += [f"{e} {standard[e]['basis']} {standard[e]['vps']}" for e in species]
            lines += ['Definition.of.Atomic.Species>', f'Atoms.Number {len(elements)}',
                      'Atoms.SpeciesAndCoordinates.Unit Ang', '<Atoms.SpeciesAndCoordinates']
            for i, (e, r) in enumerate(zip(elements, pos), 1):
                pop = rules[e]['valence_electrons'] / 2
                lines.append(f'{i} {e} ' + ' '.join(f'{v:.14f}' for v in r) + f' {pop} {pop}')
            lines += ['Atoms.SpeciesAndCoordinates>', 'Atoms.UnitVectors.Unit Ang', '<Atoms.UnitVectors']
            lines += [' '.join(f'{v:.14f}' for v in row) for row in cell]
            lines += ['Atoms.UnitVectors>', 'scf.XcType GGA-PBE', 'scf.SpinPolarization off',
                      'scf.SpinOrbit.Coupling off', 'scf.ElectronicTemperature 300.0',
                      'scf.energycutoff 400.0', 'scf.maxIter 300', 'scf.EigenvalueSolver band',
                      'scf.Kgrid 12 12 1', 'scf.Mixing.Type rmm-diisk', 'scf.Init.Mixing.Weight 0.1',
                      'scf.Min.Mixing.Weight 0.001', 'scf.Max.Mixing.Weight 0.3', 'scf.Mixing.History 10',
                      'scf.Mixing.StartPulay 8', 'scf.criterion 1.0e-8', 'scf.lapack.dste dstevx',
                      'MD.Type nomd', 'MD.maxIter 1', 'HS.fileout on', 'HS.fileout.version 3', 'Band.dispersion off']
            (raw / 'openmx.dat').write_text('\n'.join(lines) + '\n')
            library = {}
            for e in species:
                pao = OMX / 'DFT_DATA19/PAO' / (standard[e]['basis'].split('-')[0] + '.pao')
                assert pao.exists(), pao
                library[e] = dict(basis=standard[e]['basis'], vps_name=standard[e]['vps'],
                                  pao=str(pao), pao_sha256=sha(pao), **rules[e])
            out['materials'][m] = dict(**meta_info, failed=False, candidates=candidates,
                excluded_candidates=excluded_candidates, chosen=choice, elements=elements,
                cell_ab_swapped_for_handedness=swapped, cell_A=cell.tolist(), positions_A=pos.tolist(),
                vacuum_A=float(cell[2, 2] - thickness), species=library, excluded_bands=excluded,
                raw_input=str(raw / 'openmx.dat'), raw_input_sha256=sha(raw / 'openmx.dat'))
    dump(BASE / 'dft-registration.json', out)
    # Register disjoint 224 development points and frozen L6 / L7 configs.
    rng = np.random.default_rng(DEVELOPMENT_SEED)
    q = np.c_[rng.random((224, 2)), np.zeros(224)]
    for mesh_n in (16, 24):
        assert not np.any(np.all(np.isclose(q[:, :2] * mesh_n, np.round(q[:, :2] * mesh_n), atol=1e-9, rtol=0), axis=1))
    dump(BASE / 'points/development224.json', q.tolist())
    dump(BASE / 'point-registration.json', dict(
        development_seed=DEVELOPMENT_SEED, development_count=224,
        disjoint_from_meshes=[[16, 16, 1], [24, 24, 1]],
        holdout_seed=HOLDOUT_SEED, holdout_count=1000,
        holdout_generation='only after all L6 and L7 endpoints are frozen',
        holdout_used_for_selection=False,
        development_sha256=sha(BASE / 'points/development224.json'),
    ))
    cfg_hashes = {}
    for m, v in out['materials'].items():
        if v.get('failed'):
            continue
        l6_cfg = {'target': {'auto': True}}
        l7_cfg = {'target': {'auto': True}, **L7_GLOBAL_SUBSPACE_OPT}
        p6 = BASE / 'configs' / 'l6' / f'{m}.json'
        p7 = BASE / 'configs' / 'l7' / f'{m}.json'
        dump(p6, l6_cfg); dump(p7, l7_cfg)
        cfg_hashes[m] = {'l6': sha(p6), 'l7': sha(p7)}
    dump(BASE / 'config-registration.json', cfg_hashes)
    eligible = [m for m, v in out['materials'].items() if not v.get('failed')]
    absent = [m for m, v in out['materials'].items() if v.get('failed')]
    print(f'Preregistered {len(out["materials"])} materials: {len(eligible)} eligible, {len(absent)} absent from C2DB')
    print('Eligible:', eligible)
    print('Absent:', absent)


def dft(m):
    reg = json.loads((BASE / 'dft-registration.json').read_text()); meta = reg['materials'][m]
    assert (BASE / 'preregistration-commit.json').exists(), 'Registration must be committed before DFT'
    p = Path(meta['raw_input']).parent; assert sha(p / 'openmx.dat') == meta['raw_input_sha256']
    result = BASE / 'dft' / m / 'result.json'; assert not result.exists()
    r = dict(material=m, failed=True, phase='scf'); t = time.monotonic()
    try:
        with (p / 'scf.log').open('w') as log:
            rc = subprocess.run([str(OMX / 'bin/openmx'), 'openmx.dat', '-nt', '8'], cwd=p,
                env=dict(os.environ, OMP_NUM_THREADS='8', I_MPI_FABRICS='shm'),
                stdout=log, stderr=subprocess.STDOUT, timeout=12600).returncode
        text = (p / 'scf.log').read_text(); norms = re.findall(r'NormRD\s*=\s*([\d.Ee+\-]+)', text)
        r.update(returncode=rc, scf_last_normRD=float(norms[-1]) if norms else None,
                 scf_iterations=len(norms))
        assert rc == 0 and 'The calculation was normally finished.' in text, 'SCF execution failed'
        assert norms and float(norms[-1]) < 1e-8, 'SCF did not converge; no parameter retry'
        r['phase'] = 'preprocess'
        for name, args in [('convert-new', [DOCK, 'convert', 'openmx', 'to-deeph', str(p),
                 str(p.parent / 'deeph-new'), '-t', '-1', '-j', '1']),
                 ('convert-legacy', [DOCK, 'convert', 'deeph', 'downgrade', str(p.parent / 'deeph-new'),
                 str(p.parent / 'preprocessed'), '-t', '-1', '-j', '1'])]:
            with (p.parent / (name + '.log')).open('w') as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
        pre = p.parent / 'preprocessed'; shutil.copyfile(pre / 'hamiltonians.h5', pre / 'hamiltonians_pred.h5')
        assert all((pre / f).exists() for f in FILES)
        r.update(failed=False, inputs=str(pre), input_sha256={f: sha(pre / f) for f in FILES},
                 raw_output_sha256={f: sha(p / f) for f in ['openmx.out', 'openmx.scfout', 'scf.log']})
    except Exception as e:
        r['error'] = str(e)
    r['seconds'] = time.monotonic() - t; dump(result, r); print(json.dumps(r), flush=True)


def submit_dft():
    assert (BASE / 'preregistration-commit.json').exists(), 'Commit preregistration first'
    assert not (BASE / 'dft-submission.json').exists()
    reg = json.loads((BASE / 'dft-registration.json').read_text()); ids = {}
    for i, m in enumerate(MATS):
        if reg['materials'][m].get('failed'):
            continue
        p = BASE / f'dft-{m}.pbs'
        p.write_text(f'''#!/bin/bash
#PBS -N gen-dft-{i}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o {BASE}/dft-{m}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" {HERE}/new_materials.py dft '{m}'
''')
        ids[m] = subprocess.check_output(['qsub', str(p)], text=True).strip()
    dump(BASE / 'dft-submission.json', ids)
    # Chain training-only prediction + model job submission via afterany so 1 DFT failure never blocks others.
    dep = ':'.join(ids.values())
    pred_pbs = BASE / 'predict.pbs'
    pred_pbs.write_text(f'''#!/bin/bash
#PBS -N gen-predict
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:45:00
#PBS -W depend=afterany:{dep}
#PBS -j oe
#PBS -o {BASE}/predict-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" {BASE}/predict_training.py all
"$AW_PYTHON" {BASE}/run_material.py submit
''')
    pred_id = subprocess.check_output(['qsub', str(pred_pbs)], text=True).strip()
    dump(BASE / 'predict-submission.json', {'job_id': pred_id, 'afterany': ids})
    print(json.dumps({'dft': ids, 'predict': pred_id}, indent=2))


if __name__ == '__main__':
    if sys.argv[1] == 'preregister':
        preregister()
    elif sys.argv[1] == 'submit':
        submit_dft()
    elif sys.argv[1] == 'dft':
        dft(sys.argv[2])
    else:
        raise ValueError(sys.argv[1])
