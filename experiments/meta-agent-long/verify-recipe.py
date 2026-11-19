"""Fixed exploratory verification, no optimization over configurations or blind use."""
import concurrent.futures,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/meta-agent-llm'))
from common import registration,short_config,long_run,development,BASE,INIT,dump,sha,AO,Model,target_bands,evaluate
OUT=BASE.parent/'fixed-recipe-20261119';HERE=Path(__file__).parent
SEEDS=[2026111921,2026111922,2026111923]
def register():
 if (HERE/'recipe-configs.json').exists():raise ValueError('Already registered')
 old=BASE.parent/'meta-agent-short-20261119/runs/ZrS2/2026111902/D/winner-selection.json'
 z=short_config(json.loads(old.read_text())['winner']['config']);z['semicore_min_bands']=4
 g=short_config(registration('GaS')['config']);r=registration('GaS');removed=r['shells']['Z31-l0-r1'];pool=sorted(set(g['scdm_column_pool'])-set(removed))
 # Training extrema already recorded by the completed pilot, fixed common target.
 candidates=json.loads((BASE/'pilot/GaS/candidates.json').read_text());shared=BASE.parent/'meta-agent-short-20261119/runs/GaS/2026111901/shared.json';ready=json.loads(shared.read_text());L=ready['L'];U=ready['U'];W=U-L
 transfer=dict(g,num_wann=22,scdm_column_pool=pool,target_orbitals=pool,scdm_mu=U+.05*W,scdm_sigma=.2*W,scdm_frozen_bounds=z['scdm_frozen_bounds'],scdm_entanglement='erfc')
 dump(HERE/'recipe-configs.json',dict(ZrS2=dict(config=z,source=str(old),source_sha256=sha(old)),GaS=dict(config=transfer,removed_Ga_columns=removed,L=L,U=U,W=W),GaS_baseline=dict(config=g),seeds=SEEDS,path=[[0,0,0],[.5,0,0],[1/3,1/3,0],[0,0,0]]))
def run():
 c=json.loads((HERE/'recipe-configs.json').read_text());OUT.mkdir(exist_ok=True,parents=True)
 if list(OUT.iterdir()):raise ValueError('Refuse existing results')
 dump(OUT/'registration.json',dict(config_sha256=sha(HERE/'recipe-configs.json'),commit=__import__('os').environ['AW_CODE_COMMIT']))
 def task(t):
  name,seed=t;m='GaS' if name.startswith('GaS') else 'ZrS2';return long_run(m,c[name]['config'],OUT/name/str(seed),seed)
 with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
  for _ in pool.map(task,[(n,s) for n in ['ZrS2','GaS','GaS_baseline'] for s in SEEDS]):pass
 plot()
def plot():
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 c=json.loads((HERE/'recipe-configs.json').read_text());vertices=np.array(c['path']);q=np.vstack([np.linspace(a,b,100,endpoint=False) for a,b in zip(vertices[:-1],vertices[1:])]+[vertices[-1:]])
 summary={}
 for m in ['ZrS2','GaS']:
  r=registration(m);cfg=c[m]['config'];ao=AO(r['inputs']);o=cfg['common_target_offset'];n=cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n];distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0)@ao.B.T,axis=1))];ticks=distance[[0,100,200,300]]
  names=[m] if m=='ZrS2' else ['GaS_baseline','GaS'];fig,axes=plt.subplots(len(names),3,figsize=(15,4*len(names)),squeeze=False,sharex=True,sharey=True);data=dict(kpoints=q.tolist(),distance=distance.tolist(),reference_eV=ref.tolist(),fermi_eV=ao.ef,models={});summary[m]={}
  for row,name in enumerate(names):
   cfg=c[name]['config'];values=[];path_values=[];gradients=[];convergence=[]
   for col,seed in enumerate(SEEDS):
    ax=axes[row,col];d=OUT/name/str(seed);receipt=json.loads((d/'receipt.json').read_text());ax.set_title(f'{name} · seed {seed}');ax.set_xticks(ticks,['Γ','M','K','Γ']);ax.axhline(0,color='.6',lw=.5);ax.set_ylabel('E − Ef (eV)')
    if receipt['failed']:ax.text(.5,.5,'FAILED',transform=ax.transAxes,ha='center');continue
    pred=target_bands(d,q,cfg);full=Model(d).bands(q);values.append(receipt['metrics']['all_target']['RMS_meV']);path_values.append(float(1000*np.sqrt(np.mean((pred-ref)**2))));gradients.append(receipt['gradient']);convergence.append(receipt['converged']);data['models'][f'{name}/{seed}']=dict(bands_eV=full.tolist(),target_eV=pred.tolist(),receipt=receipt)
    ax.plot(distance,ref[:,0]-ao.ef,color='black',lw=1,label='Reference');ax.plot(distance,pred[:,0]-ao.ef,color='#d94832',lw=.8,ls='--',label='Wannier')
    ax.plot(distance,ref[:,1:]-ao.ef,color='black',lw=1);ax.plot(distance,pred[:,1:]-ao.ef,color='#d94832',lw=.8,ls='--');ax.legend(fontsize=8);ax.set_ylim(ref.min()-ao.ef-.5,ref.max()-ao.ef+.5)
    if full.shape[1]>n:ax.plot(distance,full[:,n:]-ao.ef,color='#4a90c2',alpha=.35,lw=.5,ls=':')
   summary[m][name]=dict(development_RMS_each_meV=values,median_meV=float(np.median(values)) if len(values)==3 else None,path_RMS_each_meV=path_values,gradients=gradients,converged=convergence)
  fig.tight_layout();fig.savefig(OUT/f'{m}-bands.png',dpi=160);fig.savefig(OUT/f'{m}-bands.pdf');plt.close(fig);dump(OUT/f'{m}-plot-data.json',data)
 dump(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':register() if sys.argv[1]=='register' else plot() if sys.argv[1]=='plot' else run()
