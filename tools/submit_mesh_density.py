"""Snapshot and submit all 78 registered mesh trials in four PBS allocations."""
import argparse
import shlex
import shutil
import subprocess
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump
from workflow.run import ROOT,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--env',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();env=a.env.resolve()
    reg=load(out/'registration.json')
    if (out/'submission.json').exists():raise ValueError('Refuse resubmission')
    snapshot=out/'source';snapshot.mkdir(exist_ok=False)
    names=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    hashes={}
    for name in names:
        src=ROOT/name
        if not name or not src.is_file():continue
        dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dest);hashes[name]=sha(dest)
    dump(out/'source-sha256.json',hashes)
    tasks=[(m,n) for m in reg['materials'] for n in reg['meshes']];jobs=[]
    q=lambda x:shlex.quote(str(x))
    for group in range(4):
        selected=tasks[group::4];script=out/f'group-{group}.pbs'
        lines=[f'''#!/bin/bash
#PBS -N mesh-group{group}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=88gb
#PBS -l walltime=03:00:00
#PBS -j oe
#PBS -o {out}/group-{group}-pbs.log
set -uo pipefail
source {q(env)}
cd {q(snapshot)}
''']
        for m,n in selected:
            lines.append(f'( "$AW_PYTHON" tools/mesh_density.py run --output {q(out)} --material {q(m)} --mesh {n} > {q(out/f"{m}-{n}.log")} 2>&1; echo $? > {q(out/f"{m}-{n}.exit")} ) &\n')
        lines.append('wait\n');script.write_text(''.join(lines))
        job=subprocess.check_output(['qsub',str(script)],text=True).strip()
        jobs.append(dict(group=group,job_id=job,tasks=selected))
        dump(out/'submission.json',jobs)
        print(group,job,len(selected),flush=True)


if __name__=='__main__':main()
