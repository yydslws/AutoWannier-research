"""Finite PBS dependency graph: pilots -> uniform cap -> paired arms -> blind report."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
from prepare import ROOT, digest, dump


def uniform_cap(base):
    summaries = [json.loads((base/'pilot'/m/'summary.json').read_text()) for m in ('ZrS2','GaS')]
    cap = max(s['selected_seconds'] or 0 for s in summaries)
    if cap not in (40,120,300):
        raise ValueError('Independent pilots incomplete')
    for material in ('ZrS2','GaS'):
        subprocess.run([os.environ['AW_PYTHON'], str(ROOT/'experiments/meta-agent/pilot.py'),
                        material, '--resume', '--minimum-cap', str(cap)], check=True)
    subprocess.run([os.environ['AW_PYTHON'], str(ROOT/'experiments/meta-agent/select_cap.py')], check=True)


def schedule(base, envfile, submit):
    receipt = json.loads((base/'freeze-receipt.json').read_text())
    for name, sha in receipt['frozen_files'].items():
        if digest(ROOT/name) != sha:
            raise ValueError('Frozen protocol/config changed: '+name)
    if (base/'formal').exists() or (base/'cap-receipt.json').exists():
        raise ValueError('Existing formal/cap output; audit before scheduling')
    output = base/'pipeline'
    output.mkdir(exist_ok=False)
    q = shlex.quote
    py = q(os.environ['AW_PYTHON'])
    command = f'{py} experiments/meta-agent/'
    jobs = {}

    def job(name, hours, body, dependencies=()):
        script = output/(name+'.pbs')
        log = output/(name+'.log')
        script.write_text(f'''#!/bin/bash
#PBS -N aw-{name}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime={hours:02d}:00:00
#PBS -j oe
#PBS -o {output}/{name}-pbs.log
set -euo pipefail
source {q(str(envfile))}
export AW_META_ROOT={q(str(base))}
cd {q(str(ROOT))}
exec > {q(str(log))} 2>&1
trap 'rc=$?; echo "$rc" > {q(str(output/(name+'.exit')))}; exit "$rc"' EXIT
{body}
''')
        subprocess.run(['bash','-n',str(script)],check=True)
        if submit:
            args=['qsub']
            if dependencies:
                args += ['-W','depend=afterok:'+':'.join(jobs[n]['job_id'] for n in dependencies)]
            result=subprocess.run(args+[str(script)],check=True,text=True,capture_output=True,timeout=30)
            job_id=result.stdout.strip()
        else:
            job_id=None
        jobs[name]=dict(job_id=job_id,dependencies=list(dependencies),script=str(script))
        dump(output/'jobs.json',dict(code_root=str(ROOT),submitted=submit,jobs=jobs))

    for material in ('ZrS2','GaS'):
        job('pilot-'+material,4,
            f'{py} -m unittest discover -s experiments/meta-agent -p \'test_*.py\'\n'
            f'"$AW_JULIA" --project=. experiments/meta-agent/test_deferred_search.jl\n'
            f'{command}pilot.py {material}')
    job('uniform-cap',8,f'{command}campaign.py cap',('pilot-ZrS2','pilot-GaS'))
    arms=[]
    for material in ('ZrS2','GaS'):
        for seed in (2026111901,2026111902,2026111903):
            name=f'{material}-{seed}'
            body='\n'.join(f'{command}search.py {material} {arm} --seed {seed} --cap-receipt "$AW_META_ROOT/cap-receipt.json"' for arm in 'ABCD')
            job(name,24,body,('uniform-cap',))
            arms.append(name)
    job('final-report',4,f'{command}finalize.py freeze\n{command}finalize.py evaluate',arms)
    print(output/'jobs.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['schedule','cap'])
    p.add_argument('--env-file',type=Path)
    p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    base=Path(os.environ['AW_META_ROOT']).resolve()
    if a.phase=='cap':
        uniform_cap(base)
    else:
        if not a.env_file or not a.env_file.is_file():
            p.error('schedule requires an existing --env-file')
        schedule(base,a.env_file.resolve(),a.submit)
