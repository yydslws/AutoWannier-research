"""Register training-derived space, development references and fresh blind coordinates."""
from common import *
import scipy.linalg as la

def main():
 BASE.mkdir(exist_ok=False)
 source_seven=Path(os.environ['AW_DATA'])/'plus-six-gate-seven-20261122/registration.json'
 source_five=Path(os.environ['AW_DATA'])/'spread-form-formal-20261121/registration.json'
 seven,five=load(source_seven),load(source_five)
 q=np.array(load(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'))
 assert q.shape==(224,3)
 train=np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])
 reg=dict(materials={},development_sha256=sha(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'),protocol_sha256=sha(HERE/'README.md'),prompt_sha256=sha(HERE/'prompt.txt'),source_registration_sha256={str(p):sha(p) for p in [source_seven,source_five]},solver_file_sha256={n:sha(ROOT/n) for n in ['scdm_utils.jl','kmesh.jl','spread_functional.jl','maximally_localized.jl','scdm_entanglement.jl','jobs/job_scdm_entanglement.jl']})
 for m in MATERIALS:
  original=five['materials'][m] if m=='GaS' else seven['materials'][m]
  if m=='GaS':
   configs={j['arm']:dict(j['config']) for j in five['jobs'].values() if j['material']==m and j['mesh']==16 and j['form']=='log'}
  else:configs={a:dict(c) for a,c in original['configs'].items()}
  pre=Path(original['inputs'])
  for n,h in original['input_sha256'].items():assert sha(pre/n)==h
  ao=AO(pre);cfg=configs['A'];o,n=cfg['common_target_offset'],cfg['common_target_count'];nfull=len(ao.h[0])
  energies=[];weights=np.zeros((nfull,nfull))
  for k in train:
   phase=np.exp(2j*np.pi*ao.r@k)
   h,s=(np.einsum('r,rij->ij',phase,a) for a in [ao.h,ao.s])
   h=(h+h.conj().T)/2;s=(s+s.conj().T)/2
   e,c=la.eigh(h,s);sv,su=la.eigh(s)
   weights+=abs((su*np.sqrt(sv))@su.conj().T@c)**2/len(train)
   energies.append(e)
  energies=np.array(energies);L,U=float(energies[:,o:o+n].min()),float(energies[:,o:o+n].max());W=U-L;ef=ao.ef
  if o:assert energies[:,o].min()>energies[:,o-1].max()
  for a,c in configs.items():
   c.update(spread_form='log',kmesh=[16,16,1],use_MLWF=True,mlwf_iterations=10000000,mlwf_seconds=600.,mlwf_g_tol=1e-6,mlwf_f_tol=0.,mlwf_restarts=0,mlwf_backend='native',scdm_frozen=True,scdm_frozen_prefix=0)
   c.pop('mlwf_initial_global_seed',None)
   upper=2. if a=='A' else 3.6
   if a=='B':
    step=0
    while np.max(((energies>=L-.1)&(energies<=ef+upper)).sum(axis=1))>c['num_wann']:
     step+=1;upper=3.6-.2*step
     if upper<=.1:raise ValueError('B default frozen upper not feasible')
   c['scdm_frozen_bounds']=[L-.1-ef,upper]
  shell_character={k:dict(target_per_band=weights[np.array(ids)-1,o:o+n].sum(axis=0).tolist(),excluded_fraction=float(weights[np.array(ids)-1,:o].sum()/len(ids)),AO_columns=ids) for k,ids in original['shells'].items()}
  folder=BASE/'metadata'/m;folder.mkdir(parents=True)
  np.savez_compressed(folder/'spectra.npz',training_k=train,training_full=energies,development_k=q,development_reference=ao.bands(q)[:,o:o+n])
  r=dict(inputs=str(pre),input_sha256=original['input_sha256'],configs=configs,config=configs['A'],shells=original['shells'],shell_projection=shell_character,L=L,U=U,W=W,physical_Ef=ef,full_band_count=nfull,reference_sha256=sha(folder/'spectra.npz'))
  r['space']=dict(max_extra=min(12,nfull-o-n),mu=[min(ef-40,L-W),max(ef+20,U+W)],sigma=[.05,max(20.,2*W)],frozen_lower=[min(-12.,L-.1-ef),-.1],frozen_upper=[.1,12.],shells=original['shells'],common_target_offset=o,common_target_count=n,exclude_bands_fixed=o)
  reg['materials'][m]=r
  print('registered',m,'target',o,n,'L/U',L,U,flush=True)
 rng=np.random.default_rng(2026112251);blind=[]
 excluded=np.vstack([q,train,np.array([[i/12,j/12,0.] for i in range(12) for j in range(12)])])
 while len(blind)<1000:
  k=np.r_[rng.random(2),0.]
  d=(excluded-k+.5)%1-.5
  if np.min(np.linalg.norm(d,axis=1))>1e-10:blind.append(k.tolist())
 dump(HERE/'blind-kpoints.json',blind)
 reg['blind']=dict(seed=2026112251,count=1000,sha256=sha(HERE/'blind-kpoints.json'),energies_evaluated=False)
 dump(HERE/'registration.json',reg)
 dump(BASE/'preparation.json',dict(registration_sha256=sha(HERE/'registration.json'),formal_historical_points_read=False,blind_reference_evaluated=False))

if __name__=='__main__':main()
