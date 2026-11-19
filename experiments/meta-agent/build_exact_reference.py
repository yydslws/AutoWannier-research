"""Run frozen archived generator for a diagnostic cache only; never install into solver."""
import argparse
import json
import os
from pathlib import Path
import time
from exact_preflight import load_archive
from prepare import dump,digest

p=argparse.ArgumentParser();p.add_argument('--incoming',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise SystemExit('Preserve existing reference; choose a fresh output directory')
a.output.mkdir(parents=True)
base=Path(os.environ['AW_DATA'])/'meta-agent';inputs=base/'inputs/ZrS2'
script=base/'overlap-investigation/github-reference/archive/exact-pao/exact_pao.py'
paodir=a.incoming/'source/share/lws/environments/openmx-3.9-overlap/openmx3.9/DFT_DATA19/PAO'
config=dict(deeph_dir=str(inputs),species=['Zr','S','S'],pao_files={s:str(paodir/f'{s}7.0.pao') for s in ['Zr','S']},
            kmesh=[12,12,1],quadrature=[240,140,48],exact_cache=str(a.output/'exact-overlap.h5'))
dump(a.output/'config.json',config)
m=load_archive(script);original=m.block;completed=[];start=time.monotonic()
def logged_block(key,quality=(100,60,32),bs=None):
    t=time.monotonic();result=original(key,quality,bs)
    row=dict(key=list(key),quality=list(quality),seconds=time.monotonic()-t)
    completed.append(row);dump(a.output/'progress.json',dict(blocks=completed,elapsed_seconds=time.monotonic()-start))
    print(json.dumps(row),flush=True)
    return result
m.block=logged_block
try:
    report=m.produce(config)
except Exception as e:
    dump(a.output/'receipt.json',dict(success=False,error=str(e),completed_blocks=len(completed),
        elapsed_seconds=time.monotonic()-start,archive_sha256=digest(script)))
    raise
else:
    dump(a.output/'receipt.json',dict(success=True,completed_blocks=len(completed),
        elapsed_seconds=time.monotonic()-start,archive_sha256=digest(script),
        cache_sha256=digest(a.output/'exact-overlap.h5'),
        note='Archived generator unmodified, only external logging wrapper; not connected to a production solver')))
