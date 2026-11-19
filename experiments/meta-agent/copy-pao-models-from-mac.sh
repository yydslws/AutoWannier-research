#!/bin/bash
# Run on the Mac. Reads papp data only; creates a fresh incoming directory on w003.
set -euo pipefail
stamp=$(date +%Y%m%d-%H%M%S)
destination=/home/public/dftcourse3/liwensheng/autowannier-data/meta-agent/overlap-investigation/incoming-pao-models-$stamp
scratch_dir=$(mktemp -d "${TMPDIR:-/tmp}/aw-pao-models.XXXXXX")
trap 'rm -rf "$scratch_dir"' EXIT
ssh papp-gpu-bz 'python3 -' > "$scratch_dir/reference.tar" <<'PY'
from pathlib import Path
import hashlib,io,json,os,re,subprocess,sys,tarfile,time
base=Path('/share/lws/projects/autowannier');files=set();notes=[]
raw=base/'control/rerun-20261110/outputs/benchmark-method/15/data/ZrS2/raw'
for folder in [raw,base/'control/rerun-20261110/outputs/benchmark-method/7/data/GaS/raw']:
    if not folder.is_dir():notes.append('Missing raw directory: '+str(folder));continue
    for p in folder.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.dat','.out','.json','.log') and p.stat().st_size<=20*1024**2:
            files.add(p)
models=[base/'control/ablation-20261111/outputs/T2-ZrS2-search-202611113/36035/t0082',
        base/'control/ablation-equal-budget-20261111/outputs/ZrS2-combined-202611113/36241/ZrS2-combined-202611113-x5/models/0003']
for folder in models:
    for name in ['H_k_wann.h5','S_k_wann.h5','W_AO.h5','U_optimized.h5','report.json','disentangle-report.json','config.json','evaluation.json','relative-window.json','receipt.json']:
        p=folder/name
        if p.is_file():files.add(p)
    if not folder.exists():notes.append('Missing historical model directory: '+str(folder))
# Search only for the actual species PAO files; preserve every candidate's path and hash.
roots=[p for p in ['/share/lws','/opt','/usr/local','/home/lws'] if Path(p).is_dir()]
try:
    result=subprocess.run(['find']+roots+['-type','f','-name','*.pao','-print'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=55,universal_newlines=True)
    listing=result.stdout
    if result.returncode:notes.append('PAO discovery had unreadable paths; continued with readable results')
except subprocess.TimeoutExpired as e:
    listing=e.stdout or b''
    if isinstance(listing,bytes):listing=listing.decode(errors='replace')
    notes.append('PAO discovery interrupted at 55 seconds; listing may be incomplete')
for name in listing.splitlines():
    p=Path(name)
    if re.match(r'^(Zr|S|Ga)[0-9].*\.pao$',p.name,re.I) and p.is_file() and p.stat().st_size<20*1024**2:
        files.add(p)
if not files:raise SystemExit('No requested source files found')
if len(files)>250:raise SystemExit('Too many PAO candidates; narrow discovery before transfer')
receipt=dict(created_epoch=time.time(),files={},notes=notes,source_read_only=True)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
    for p in sorted(files):
        data=p.read_bytes();before=hashlib.sha256(data).hexdigest();arc='source/'+str(p).lstrip('/')
        info=tarfile.TarInfo(arc);info.size=len(data);info.mode=0o600
        archive.addfile(info,io.BytesIO(data))
        after=hashlib.sha256(p.read_bytes()).hexdigest()
        if before!=after:raise RuntimeError('Source changed during read: '+str(p))
        receipt['files'][arc]=dict(source=str(p),bytes=len(data),sha256=before)
    data=(json.dumps(receipt,indent=2)+'\n').encode();info=tarfile.TarInfo('source-receipt.json');info.size=len(data);info.mode=0o600
    archive.addfile(info,io.BytesIO(data))
print('Collected %d files; %s'%(len(files),'; '.join(notes)),file=sys.stderr)
PY
archive_sha=$(shasum -a 256 "$scratch_dir/reference.tar" | cut -d ' ' -f 1)
ssh cmt "test ! -e '$destination' && mkdir -p '$destination'"
ssh cmt "cat > '$destination/reference.tar'" < "$scratch_dir/reference.tar"
ssh cmt "cd '$destination' && echo '$archive_sha  reference.tar' | sha256sum -c - && tar -xf reference.tar"
echo "Copied read-only PAO/model evidence to: $destination"
echo "Archive SHA256: $archive_sha"
