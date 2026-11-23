"""Verify all active candidate inputs against the development registration."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.prepare import prepare
from workflow.configuration import active_config
from workflow.selection import load,dump,digest
from workflow.run import ROOT,sha


def verify(base, output):
    registration=load(base/'registration.json'); rows=[]
    for material,meta in registration['materials'].items():
        config_path=ROOT/'experiments/final-validation/configs'/f'{material}.json'
        points_path=config_path.parent/('development-new224.json' if meta['new_material'] else 'development-old224.json')
        current,_,_,info=prepare(load(config_path),Path(meta['inputs']),load(points_path))
        if len(current)!=len(meta['candidates']):raise ValueError('Candidate count changed')
        for new,old in zip(current,meta['candidates']):
            if active_config(new['config'])!=active_config(old['config']):
                raise ValueError(f'Active config changed: {material}/{new["id"]}')
            if new['id']!=old['id'] or new['error']!=old['error']:
                raise ValueError('Candidate identity or capacity status changed')
        rows.append(dict(material=material,candidates=len(current),config_sha256=sha(config_path),
                         active_configs_sha256=digest([active_config(c['config']) for c in current]),
                         target_offset=info['target_offset'],target_count=info['target_count']))
        print(material,'PASS',flush=True)
    sources=[*(ROOT/'workflow').glob('*.py'),*ROOT.glob('*.jl'),ROOT/'jobs/job_scdm_entanglement.jl',Path(__file__).resolve()]
    dump(output,dict(passed=True,registration_sha256=sha(base/'registration.json'),materials=rows,development_only=True,
                     source_sha256={str(path.relative_to(ROOT)):sha(path) for path in sources}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();verify(a.base,a.output)
