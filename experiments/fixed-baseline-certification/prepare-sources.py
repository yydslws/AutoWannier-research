"""Export exact-iteration copies, changing stopping budgets only."""
from pathlib import Path
import sys,json,difflib,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'baselines'))
from materialize import materialize
for layer in ('fixed','fixed-eigpair'):
 dest=Path(os.environ['AW_RUNS'])/'certification-exact'/'sources'/layer
 # Keep report labels stable while pinning the historical pre-promotion code.
 materialize('fixed-pre-eigpair' if layer=='fixed' else layer,dest,True)
 p=dest/'maximally_localized.jl';old=p.read_text()
 # Zero tolerances still stop when two floating-point values are exactly equal.
 # Negative thresholds disable comparisons against nonnegative residuals.
 needle='        show_trace = true,'
 assert old.count(needle)==1
 new=old.replace(needle,'        x_abstol = -Inf, x_reltol = -Inf, f_abstol = -Inf,\n'+needle)
 p.write_text(new)
 (dest/'fixed-iterations.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/maximally_localized.jl',tofile='b/maximally_localized.jl')))
 manifest=dest/'source-manifest.json';d=json.loads(manifest.read_text());d['fixed_iterations_harness']=True;manifest.write_text(json.dumps(d,indent=2)+'\n')
