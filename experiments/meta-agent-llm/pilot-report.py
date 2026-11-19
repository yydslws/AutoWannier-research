"""Render every proxy rank/feasibility result without blind access."""
from common import *
from pilot import candidates
text=['# Short/long MLWF proxy validation','', 'Ten fixed initial candidates per material, plus three feasibility-only broad-weight supplements registered before long-run rankings. All attempts and failures are retained. Long error is the median of three independent 600-second MLWF initializations. Short errors use deterministic SCDM gauge. Correlations describe interpolation error rankings, not optimizer convergence.','']
manifest={}
for m in ['ZrS2','GaS']:
 text += [f'## {m}','']
 for p in sorted((BASE/'pilot'/m).glob('correlation-*.json'),key=lambda p:int(p.stem.split('-')[-1])):
  r=json.loads(p.read_text());assert len(r['rows'])==len(candidates(m));manifest[str(p)]=sha(p)
  text += [f"{r['steps']} steps: paired={r['paired_valid']}, Spearman={r['spearman']}, Kendall tau-b={r['kendall']}, top-three overlap={r['top3_overlap']}, passed={r['passed']}.",'', '| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |','|---|---:|---:|---:|---:|---:|---:|---|']
  for row in r['rows']:
   text.append('| '+' | '.join(str(row.get(k,'—')) for k in ['name','short','long','short_rank','long_rank','converged','short_iterations','error'])+' |')
  text+=['']
 for name,c in candidates(m):
  for seed in INIT:
   path=BASE/'pilot'/m/name/f'long-{seed}/receipt.json';manifest[str(path)]=sha(path)
(HERE/'PROXY_VALIDATION.md').write_text('\n'.join(text)+'\n');dump(HERE/'pilot-manifest.json',manifest)
