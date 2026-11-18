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
BUDGET_ENV={'mlwf_iterations':'AW_ITERATIONS','mlwf_g_tol':'AW_G_TOL',
            'mlwf_f_tol':'AW_F_TOL','mlwf_seconds':'AW_SECONDS'}

def baseline_source(out,layer,harness=False):
 """Export the all-off baseline once; re-export if a different layer is cached."""
 source=out/'.baseline-source';manifest=source/'source-manifest.json'
 cached=json.loads(manifest.read_text()) if manifest.exists() else {}
 if cached.get('layer')!=layer or cached.get('harness',False)!=harness:materialize(layer,source,harness)
 return source

if __name__=='__main__':
 cfg=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);c,active=normalize(json.loads(cfg.read_text()));target=out/'structured-config.json';target.write_text(json.dumps(c,indent=2)+'\n')
 entry=None;environment={}
 if not active:
  layer=baseline_name(c.get('baseline',DEFAULT_BASELINE))
  environment={env:str(c[key]) for key,env in BUDGET_ENV.items() if key in c}
  source=baseline_source(out,layer,bool(environment))
  entry=str(source/'sparse_calc_scdm_frozen_band.jl')
 print(json.dumps(dict(entry=entry,config=str(target),environment=environment)))
