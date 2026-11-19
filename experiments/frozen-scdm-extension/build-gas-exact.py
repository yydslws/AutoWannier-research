"""Generate audited GaS PAO diagnostic cache; refuse overwrite or failed b=0 audit."""
import importlib.util,json,os,time,hashlib
from pathlib import Path
base=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
out=base/'exact-mlwf/GaS-cache';out.mkdir(parents=True,exist_ok=False)
old=Path(os.environ['AW_DATA'])/'meta-agent/overlap-investigation'
pao=old/'incoming-pao-models-20261119-101405/source/share/lws/environments/openmx-3.9-overlap/openmx3.9/DFT_DATA19/PAO'
script=Path(__file__).parent/'exact-reference/exact_pao.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(script)=='801cc2798840f426ba5b49c3a9f1d83aa7cda2161ebe09bf11b7ed50823f5065'
cfg=dict(deeph_dir=str(Path(os.environ['AW_DATA'])/'meta-agent/inputs/GaS'),species=['Ga','Ga','S','S'],
 pao_files={s:str(pao/f'{s}7.0.pao') for s in ['Ga','S']},kmesh=[12,12,1],quadrature=[240,140,48],exact_cache=str(out/'exact-overlap.h5'))
(out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
spec=importlib.util.spec_from_file_location('archived_exact',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
start=time.monotonic();original=m.block;rows=[]
def block(key,quality=(100,60,32),bs=None):
 t=time.monotonic();got=original(key,quality,bs);rows.append(dict(key=list(key),seconds=time.monotonic()-t))
 (out/'progress.json').write_text(json.dumps(rows,indent=2)+'\n');return got
m.block=block
try:
 m.produce(cfg)
except Exception as ex:
 (out/'receipt.json').write_text(json.dumps(dict(success=False,error=str(ex),seconds=time.monotonic()-start))+'\n');raise
else:
 (out/'receipt.json').write_text(json.dumps(dict(success=True,cache_sha256=sha(out/'exact-overlap.h5'),seconds=time.monotonic()-start,archive_sha256=sha(script)),indent=2)+'\n')
