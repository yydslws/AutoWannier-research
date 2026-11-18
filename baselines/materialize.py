"""Export pinned algorithm sources without touching historical checkouts or data.

One baseline and one upstream reference are pinned to real commits:
  original  1278e092  the upstream author's code, unchanged (reference only)
  fixed     5c776489  original + five numerical fixes (decf7dc) + stable polar
                      factor for near-singular Ksi'Ksi (the default baseline)
One certification-only candidate is built by patching `fixed`:
  fixed-eigpair       fixed + energy/eigenvector pairing in the Arpack jobs.
                      Not selectable from configs until it passes regression.
"""
from pathlib import Path
import argparse, difflib, hashlib, json, subprocess
ROOT=Path(__file__).resolve().parents[1]
# Full SHAs: resolving short SHAs at import time crashed shallow clones.
COMMITS={'original':'1278e092eec95d5c66f0d78f275e1e7b0ef2ffb8','fixed':'5c776489812c5811cf962311a3b1a9a1563bbca6'}
def require_commit(commit):
 """Fail with a fix-it message when the pinned commit is not in the local object store."""
 if subprocess.run(['git','-C',str(ROOT),'cat-file','-e',commit+'^{commit}'],capture_output=True).returncode!=0:
  raise RuntimeError(f'pinned baseline commit {commit} is not available in {ROOT} (shallow clone or source archive?). '
                     f'Fetch it with: git -C {ROOT} fetch --depth=1 origin {commit}')

# fixed-eigpair: Arpack returns unit Euclidean-norm Ritz vectors, so X'SX is
# diagonal with unequal entries; orthonormalizing with its eigenvectors in
# eigen()'s ascending order (X*V*D^-1/2) permutes the columns, and egval[i] no
# longer labels column i. The SCDM smearing weights and QR column choice then
# use the wrong energies. The candidate sorts by energy and uses the symmetric
# factor X*V*D^-1/2*V', which keeps column order. It changes outputs whenever
# the permutation was nontrivial, so it needs its own regression first.
def _pairing(indent,center):
 sort=(f'{indent}egval = real(1 ./ egval_inv) .+ {center}\n{indent}egvec = X\n',
       f'{indent}egval = real(1 ./ egval_inv) .+ {center}\n{indent}egvec = X\n'
       f'{indent}# sort by energy so that egval[i] labels column i\n'
       f'{indent}order = sortperm(egval); egval = egval[order]; egvec = egvec[:, order]\n')
 symmetric=(f'{indent}egvec_ortho = egvec * V_valid * D_inv_sqrt\n',
            f"{indent}egvec_ortho = egvec * V_valid * D_inv_sqrt * V_valid'  # symmetric factor keeps column order\n")
 return [sort,symmetric]
EIGENPAIRS={'jobs/job_anchor.jl':_pairing('    ','fermi_level')+[('    egval_valid = egval[valid_idx]\n','    egval_valid = egval  # columns are no longer permuted\n')],
            'jobs/job_diag_all_k.jl':_pairing('            ','energy_center')}
PATCHES={'fixed-eigpair':('fixed',EIGENPAIRS)}
LAYERS=(*COMMITS,*PATCHES)

def apply_patches(layer,dest):
 """Apply the exact replacements of a patched layer; each must match once."""
 _,edits=PATCHES[layer];diff=[]
 for name,pairs in edits.items():
  p=dest/name;old=p.read_text();new=old
  for before,after in pairs:
   assert new.count(before)==1,f'{layer} patch does not match {name}';new=new.replace(before,after)
  p.write_text(new);diff+=difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+name,tofile='b/'+name,n=0)
 (dest/(layer+'.patch')).write_text(''.join(diff))
def materialize(layer,destination,harness=False):
 dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
 base=PATCHES[layer][0] if layer in PATCHES else layer
 commit=COMMITS[base];require_commit(commit);files=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only',commit],text=True).splitlines();manifest={}
 for name in files:
  if name.startswith(('tests/','__pycache__/')) or not name.endswith(('.jl','.py','.toml')):continue
  data=subprocess.check_output(['git','-C',str(ROOT),'show',f'{commit}:{name}']);p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);manifest[name]=hashlib.sha256(data).hexdigest()
 if layer in PATCHES:apply_patches(layer,dest)
 if harness:
  p=dest/'maximally_localized.jl';old=p.read_text();new=old.replace('using Optim','using Optim\nconst LAST_RESULT = Ref{Any}(nothing)',1)
  new=new.replace('iterations = 500,','iterations = parse(Int, get(ENV,"AW_ITERATIONS","500")),\n        time_limit = parse(Float64, get(ENV,"AW_SECONDS","Inf")),',1)
  new=new.replace('g_tol = 1e-5,','g_tol = parse(Float64, get(ENV,"AW_G_TOL","1e-5")),',1).replace('f_tol = 1e-5,','f_tol = parse(Float64, get(ENV,"AW_F_TOL","1e-5")),',1)
  new=new.replace('return optimized_U_vec, result','LAST_RESULT[] = result\n    return optimized_U_vec, result',1)
  assert new!=old and 'LAST_RESULT[]' in new;p.write_text(new)
  (dest/'harness.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/maximally_localized.jl',tofile='b/maximally_localized.jl',n=0)))
 (dest/'source-manifest.json').write_text(json.dumps(dict(layer=layer,base=base,commit=commit,harness=harness,patched_files=sorted(PATCHES[layer][1]) if layer in PATCHES else [],original_sha256=manifest),indent=2)+'\n')
 return dest
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('layer',choices=LAYERS);p.add_argument('destination');p.add_argument('--harness',action='store_true');a=p.parse_args();print(materialize(a.layer,a.destination,a.harness))
