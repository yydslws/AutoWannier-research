import csv,itertools,json,sys
from pathlib import Path
import numpy as np
from tools.evaluation import Model, AO, read_complex
import h5py
base=Path.cwd()
r=base/'large-system-perf-20261202/stage2/r16'
entries=json.loads((base/'bulk-literature-20261201/wannier-sample/registry.json').read_text())['materials']
out=csv.writer(sys.stdout)
out.writerow('material,n_dev,n_in,n_out,window_in_RMS_meV,window_out_RMS_meV,out_fraction_SSE,box_RMS_meV,WS_RMS_meV,WS_Ef2_RMS_meV,target_freeze_fallback,target_fidelity_loss_final,near_Ef_training_projection_min,training_RMS_meV'.split(','))
for m,e in entries.items():
 d=r/('bulk-PtS2' if m=='PtS2' else m)
 model=d/'all_target'
 cfg=json.loads((model/'scdm_config.json').read_text())
 rep=json.loads((model/'disentangle-report.json').read_text())
 z=np.load(d/'development-reference.npz');q,ref=z['k'],z['reference']
 mesh=cfg['kmesh']; obj=Model(model,mesh=mesh)
 err=1000*(obj.bands(q)[:,:ref.shape[1]]-ref); ef=cfg['fermi_level']
 window=cfg.get('scdm_frozen_bounds')
 mask=(ref>=ef+window[0])&(ref<=ef+window[1]) if window else np.zeros_like(ref,dtype=bool)
 def rms(x):return np.sqrt(np.mean(x*x)) if x.size else None
 # Aggregate Nyquist copies back into their discrete Fourier residue classes.
 h={};s={}
 for rr,hh,ss in zip(obj.r,obj.h,obj.s):
  k=tuple(np.asarray(rr)%mesh); h[k]=h.get(k,0)+hh;s[k]=s.get(k,0)+ss
 lat=np.loadtxt(Path(e['inputs'])/'lat.dat').T
 shifts=np.array(list(itertools.product(range(-3,4),repeat=3)))*mesh
 R=[];H=[];S=[]
 for k in h:
  V=k+shifts; norm=np.linalg.norm(V@lat,axis=1);vectors=V[np.isclose(norm,norm.min(),rtol=0,atol=1e-8)]
  # Bound the length of all images outside the enumerated translation cube.
  assert norm.min()<3*min(mesh)*np.linalg.svd(lat,compute_uv=False)[-1]
  for v in vectors:R.append(v);H.append(h[k]/len(vectors));S.append(s[k]/len(vectors))
 obj.r,obj.h,obj.s=map(np.array,(R,H,S))
 ws=1000*(obj.bands(q)[:,:ref.shape[1]]-ref)
 sub=rep.get('subspace_opt') or {}
 grid=np.array(list(itertools.product(*[np.arange(x)/x for x in mesh])))
 ao=AO(Path(e['inputs'])); off=e['target_offset']; n=ref.shape[1]
 train=np.concatenate([ao.bands(chunk) for chunk in np.array_split(grid,64)])[:,off:off+n]
 with h5py.File(model/'H_k_wann.h5') as f: train_pred=np.linalg.eigvalsh(read_complex(f['H_k_wann']))[:,:n]
 out.writerow([m,len(q),mask.sum(),(~mask).sum(),rms(err[mask]),rms(err[~mask]),(err[~mask]**2).sum()/(err**2).sum(),rms(err),rms(ws),rms(ws[abs(ref-ef)<=2]),sub.get('target_freeze_fallback'),rep.get('target_fidelity_loss_final'),rep.get('near_Ef_training_projection_min'),rms(1000*(train_pred-train))])
