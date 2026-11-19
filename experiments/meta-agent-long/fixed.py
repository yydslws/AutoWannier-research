"""Fixed verification/transfer only. No formal blind evaluation or tuning."""
from common import *
import concurrent.futures,itertools

def run(m):
 reg=registration(m);spec=json.loads((HERE/'configs'/f'{m}-fixed.json').read_text());out=BASE/'fixed'/m;out.mkdir(parents=True,exist_ok=False)
 tasks=[('transfer',i) for i in spec['initializations']]
 if m=='GaS':tasks += [('baseline',i) for i in spec['initializations']]
 def solve(t):
  name,i=t;c=spec['config'] if name=='transfer' else spec['baseline']
  return long_run(m,c,out/name/str(i),i)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  receipts=list(pool.map(solve,tasks))
 dump(out/'complete.json',dict(material=m,receipts=receipts,code_inputs=reg['input_sha256'],summary_sha256=sha(HERE/'SUMMARY.md')))
 plot(m)

def plot(m):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 spec=json.loads((HERE/'configs'/f'{m}-fixed.json').read_text());reg=registration(m);ao=AO(reg['inputs']);c=reg['config'];n=c['common_target_count'];o=c['common_target_offset'];out=BASE/'fixed'/m
 vertices=np.array([[0,0,0],[.5,0,0],[1/3,1/3,0],[0,0,0.]])
 q=np.concatenate([np.linspace(vertices[i],vertices[i+1],101)[:-1] for i in range(3)]+[vertices[-1:]])
 cart=q@ao.B.T;dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(cart,axis=0),axis=1))];ref=ao.bands(q)[:,o:o+n]
 fig,axes=plt.subplots(1,2 if m=='GaS' else 1,figsize=(12 if m=='GaS' else 7,5),squeeze=False);arrays=dict(kpoints=q,distance=dist,reference=ref);rows=[]
 for ax,name in zip(axes[0],['transfer','baseline'] if m=='GaS' else ['transfer']):
  for j in range(n):ax.plot(dist,ref[:,j]-ao.ef,'k-',lw=.9,alpha=.6,label='Reference' if j==0 else None)
  cfg=spec['config'] if name=='transfer' else spec['baseline'];skip=cfg.get('scdm_frozen_prefix',0)
  for k,i in enumerate(spec['initializations']):
   d=out/name/str(i);r=json.loads((d/'receipt.json').read_text())
   if r['failed']:rows.append(dict(name=name,seed=i,failed=True,reason=r.get('error',r.get('returncode'))));continue
   pred=Model(d).bands(q);target=pred[:,skip:skip+n];arrays[f'{name}_{i}']=pred
   for j in range(n):ax.plot(dist,target[:,j]-ao.ef,color=['#df5b2d','#1479a8','#2b9c52'][k],lw=.8,alpha=.65,label=f'Init {i}' if j==0 else None)
   for j in range(skip+n,pred.shape[1]):ax.plot(dist,pred[:,j]-ao.ef,'--',color='gray',lw=.6,alpha=.35)
   rows.append(dict(name=name,seed=i,failed=False,development=r['metrics'],gradient=r['gradient'],converged=r['converged'],path_RMS_meV=float(1000*np.sqrt(np.mean((target-ref)**2))),path_max_meV=float(1000*np.max(abs(target-ref)))))
  ax.axhspan(-2,2,color='gold',alpha=.1);ax.axhline(0,color='gray',lw=.5);ax.set_xticks(dist[[0,100,200,300]],[r'$\Gamma$','M','K',r'$\Gamma$']);ax.set_ylabel('Energy relative to common Ef (eV)');ax.set_title(f'{m}: {name}');ax.set_ylim(float((ref-ao.ef).min()-.5),float((ref-ao.ef).max()+.5));ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(out/'bands.png',dpi=180);fig.savefig(out/'bands.pdf');plt.close(fig);np.savez(out/'band-plot-data.npz',**arrays);dump(out/'comparison.json',dict(rows=rows,config=spec))
if __name__=='__main__':run(sys.argv[1])
