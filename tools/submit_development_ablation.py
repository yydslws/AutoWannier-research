"""Snapshot the working source and submit finite development-only PBS jobs."""
import argparse
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load, dump
from workflow.run import ROOT, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--env',type=Path,required=True)
    a=p.parse_args();a.base=a.base.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    snapshot=out/'source';snapshot.mkdir(exist_ok=False)
    files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    hashes={}
    for name in files:
        path=ROOT/name
        if not name or not path.is_file():continue
        dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest);hashes[name]=sha(dest)
    dump(out/'source-sha256.json',hashes)
    quote=lambda path:shlex.quote(str(path))
    submissions=[]
    materials=list(load(a.base/'registration.json')['materials'])
    for material in ['ZrS2-reproduction']+materials:
        if material=='ZrS2-reproduction':
            command=['$AW_PYTHON','autowannier.py','select','--config','experiments/final-validation/configs/ZrS2.json',
                '--deeph_dir',load(a.base/'registration.json')['materials']['ZrS2']['inputs'],
                '--development-kpoints','experiments/final-validation/configs/development-old224.json',
                '--scdm_dir',str(out/material),'--workers','8']
        else:
            command=['$AW_PYTHON','tools/development_ablation.py',material,'--base',str(a.base.resolve()),'--output',str(out),'--workers','5']
        shell_command='"$AW_PYTHON" '+' '.join(quote(x) for x in command[1:])
        if material=='ZrS2-reproduction':
            shell_command+='\n"$AW_PYTHON" tools/compare_reproduction.py '+ ' '.join(quote(x) for x in
                [out/material/'result.json',a.base/'complete/ZrS2.json',out/'ZrS2-reproduction.csv'])
        script=out/f'{material}.pbs'
        script.write_text(f'''#!/bin/bash
#PBS -N dev-{material[:10]}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o {out/material}-pbs.log
set -euo pipefail
source {quote(a.env.resolve())}
cd {quote(snapshot)}
exec > {quote(out/(material+'.log'))} 2>&1
trap 'rc=$?; echo "$rc" > {quote(out/(material+'.exit'))}; exit "$rc"' EXIT
{shell_command}
''')
        job=subprocess.check_output(['qsub',str(script)],text=True).strip()
        submissions.append(dict(material=material,job_id=job));dump(out/'submission.json',submissions)
        print(material,job,flush=True)


if __name__=='__main__':main()
