"""Snapshot reporting/audit code and schedule aggregation after all expansion allocations."""
from pathlib import Path
import subprocess,json,shutil,hashlib
from workflow.run import ROOT

def submit(out):
    snap=out/'report-source';snap.mkdir(exist_ok=False);hashes={}
    for n in subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0'):
        p=ROOT/n
        if not n or not p.is_file():continue
        d=snap/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d);hashes[n]=hashlib.sha256(d.read_bytes()).hexdigest()
    (out/'report-source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    dep=':'.join(j['job_id'] for j in json.loads((out/'expansion-submission.json').read_text()));p=out/'report.pbs'
    p.write_text(f'''#!/bin/bash
#PBS -N ao-seed-report
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=64gb
#PBS -l walltime=01:00:00
#PBS -W depend=afterany:{dep}
#PBS -j oe
#PBS -o {out}/report-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {snap}
"$AW_PYTHON" tools/report_wannier_bootstrap.py --output {out} --verify
''')
    job=subprocess.check_output(['qsub',str(p)],text=True).strip();(out/'report-submission.json').write_text(json.dumps(dict(job_id=job,depends_on=dep),indent=2)+'\n');print(job)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);submit(p.parse_args().output)
