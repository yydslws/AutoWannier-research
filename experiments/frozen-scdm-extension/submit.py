"""Submit a finite PBS task from an immutable committed Git snapshot."""
import argparse,json,os,shlex,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('commands',nargs='+');a=p.parse_args()
root=Path(__file__).resolve().parents[2];base=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119';base.mkdir(exist_ok=True)
rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip();code=base/'code'/rev
if not code.exists():
    code.mkdir(parents=True);pr=subprocess.Popen(['git','archive',rev],cwd=root,stdout=subprocess.PIPE)
    subprocess.run(['tar','-x','-C',str(code)],stdin=pr.stdout,check=True);pr.stdout.close();assert pr.wait()==0
path=base/(a.name+'.pbs')
if path.exists():raise ValueError('Refuse task overwrite')
s=f'''#!/bin/bash
#PBS -N aw-{a.name}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o {base}/{a.name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {base}/{a.name}.log 2>&1
trap 'rc=$?; echo "$rc" > {base}/{a.name}.exit; exit "$rc"' EXIT
'''
s+='\n'.join(a.commands)+'\n';path.write_text(s)
job=subprocess.check_output(['qsub',str(path)],text=True).strip()
(base/(a.name+'.submission.json')).write_text(json.dumps(dict(job=job,commit=rev,commands=a.commands),indent=2)+'\n');print(job)
