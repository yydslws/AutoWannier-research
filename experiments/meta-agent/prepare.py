"""Prepare copied inputs and preregistered pilot configurations; never run in originals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
MATERIALS = {'MoTe2': (16, 11, 23), 'ZrS2': (4, 14, 12), 'GaS': (12, 16, 19)}
REQUIRED = ('hamiltonians_pred.h5', 'overlaps.h5', 'lat.dat', 'rlat.dat',
            'site_positions.dat', 'orbital_types.dat', 'element.dat', 'info.json')
SEEDS = (2026111911, 2026111912, 2026111913)

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def prepare(material, source, base):
    if base == ROOT or ROOT in base.parents:
        raise ValueError('Outputs must be outside the checkout')
    missing = [n for n in REQUIRED if not (source/n).is_file()]
    if missing:
        raise ValueError('Missing inputs: '+', '.join(missing))
    if json.loads((source/'info.json').read_text()).get('isspinful', False):
        raise ValueError('Only non-SOC inputs were registered')
    expected = {'MoTe2': sorted([42,52,52]), 'ZrS2': sorted([40,16,16]),
                'GaS': sorted([31,31,16,16])}[material]
    atoms = sorted(map(int, (source/'element.dat').read_text().split()))
    if atoms != expected:
        raise ValueError('Material identity differs from registered primitive cell: '+str(atoms))
    dest = base/'inputs'/material
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in REQUIRED:
        src = source/name; target = dest/name
        hashes[name] = digest(src)
        if target.exists() and digest(target) != hashes[name]:
            raise ValueError('Refusing to replace different existing input '+str(target))
        if not target.exists(): shutil.copy2(str(src),str(target))
    dump(base/'inputs'/material/'input-receipt.json',
         dict(source=str(source),material=material,sha256=hashes))
    cfg=json.loads((ROOT/'experiments/window-search/configs'/ (material+'-auto.json')).read_text())
    # Pilot exports no held-out evaluation: search, if requested, sees development only.
    cfg.update(window_search_defer_test=True, mlwf_f_tol=0,
               window_search_seed=2026111901, window_search_evaluations=6,
               window_search_population=4)
    for seconds in (40,120,300):
        for seed in SEEDS:
            c=dict(cfg, window_search='default', mlwf_seconds=seconds,
                   mlwf_initial_global_seed=seed)
            dump(base/'pilot-configs'/material/('%ds-%d.json'%(seconds,seed)),c)
    c=dict(cfg, mlwf_seconds=40, window_search='random',mlwf_initial_global_seed=SEEDS[0])
    dump(base/'pilot-configs'/material/'select-random6.json',c)
    print(json.dumps(dict(material=material,input=str(dest),pilot_configs=str(base/'pilot-configs'/material))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('material',choices=MATERIALS)
    p.add_argument('--source',type=Path)
    p.add_argument('--root',type=Path, default=Path(os.environ.get('AW_DATA','/invalid'))/'meta-agent')
    a=p.parse_args();src=a.source or ROOT/'tests'/a.material/'preprocessed'
    prepare(a.material,src.resolve(),a.root.resolve())
