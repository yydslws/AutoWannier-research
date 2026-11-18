"""Resolve the public CLI to a pinned baseline (all methods off) or opt-in methods in the current tree."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'methods'))
from switches import normalize
from materialize import materialize

DEFAULT_BASELINE='fixed'
BASELINES=('original','fixed')
# Old config values keep working. B1/B1.1/B1.2 all map to `fixed`: it equals
# B1.2 exactly, and differs from B1/B1.1 only when Ksi'Ksi is near singular.
LEGACY={'B1':'fixed','B1.1':'fixed','B1.2':'fixed','B0':'original'}
def baseline_name(value):
 if value in LEGACY:
  print(f'warning: "baseline": "{value}" is deprecated; using "{LEGACY[value]}"',file=sys.stderr);return LEGACY[value]
 if value=='B1.3' or value=='fixed-eigpair':raise ValueError('the eigenpair-pairing fix (old B1.3) is a certification candidate, not a selectable baseline; see experiments/fixed-baseline-certification')
 if value not in BASELINES:raise ValueError('baseline must be "original" or "fixed"')
 return value
def baseline_source(out,layer):
 """Export the all-off baseline once; re-export if a different layer is cached."""
 source=out/'.baseline-source';manifest=source/'source-manifest.json'
 if not manifest.exists() or json.loads(manifest.read_text()).get('layer')!=layer:materialize(layer,source)
 return source

if __name__=='__main__':
 cfg=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);c,active=normalize(json.loads(cfg.read_text()));target=out/'structured-config.json';target.write_text(json.dumps(c,indent=2)+'\n')
 entry=None
 if not active:
  layer=baseline_name(c.get('baseline',DEFAULT_BASELINE))
  source=baseline_source(out,layer)
  entry=str(source/'sparse_calc_scdm_frozen_band.jl')
 print(json.dumps(dict(entry=entry,config=str(target))))
