from common import *
import scipy.linalg as la
import copy
TRAIN=np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])
SCF=np.array([[i/12,j/12,0.] for i in range(12) for j in range(12)])

def random_points(seed,count,excluded):
 rng=np.random.default_rng(seed);q=[]
 while len(q)<count:
  x=np.r_[rng.random(2),0.];d=(excluded-x+.5)%1-.5
  if np.min(np.linalg.norm(d,axis=1))>1e-10:q.append(x)
 return np.array(q)

def shell_info(ao,pre):
 shells={};index=1
 for z,tt in zip(np.loadtxt(pre/'element.dat',dtype=int,ndmin=1),ao.types):
  radial={}
  for l in tt:
   radial[l]=radial.get(l,0)+1;key=f'Z{z}-l{l}-r{radial[l]}'
   shells.setdefault(key,[]).extend(range(index,index+2*l+1));index+=2*l+1
 return shells

def training(ao):
 en=[];weight=np.zeros((len(ao.h[0]),len(ao.h[0])));smin=float('inf');herr=serr=0.
 for k in TRAIN:
  p=np.exp(2j*np.pi*ao.r@k);h,s=[np.einsum('r,rij->ij',p,a) for a in [ao.h,ao.s]]
  herr=max(herr,float(np.max(abs(h-h.conj().T))));serr=max(serr,float(np.max(abs(s-s.conj().T))))
  h=(h+h.conj().T)/2;s=(s+s.conj().T)/2;sv,su=la.eigh(s);smin=min(smin,float(sv.min()));assert sv.min()>0
  e,c=la.eigh(h,s);en.append(e);w=abs((su*np.sqrt(sv))@su.conj().T@c)**2;assert np.max(abs(w.sum(axis=0)-1))<1e-8;weight+=w/len(TRAIN)
 assert herr<1e-6 and serr<1e-7
 return np.array(en),weight,dict(S_min_eigenvalue=smin,H_hermiticity_eV=herr,S_hermiticity=serr)

def capacity(en,L,ef,nw):
 for step in range(2000):
  u=3.6-.2*step
  if ef+u<=L-.1:return None,step,'No nonempty capacity-feasible frozen window'
  if np.max(((en>=L-.1)&(en<=ef+u)).sum(axis=1))<=nw:return u,step,None
 return None,2000,'Capacity iteration bound'

def main():
 assert not (BASE/'registration.json').exists()
 five=load(BASE.parent/'spread-form-formal-20261121/registration.json');seven=load(BASE.parent/'plus-six-gate-seven-20261122/registration.json');dft=load(HERE/'new-material-dft-registration.json')
 oldq=np.array(load(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'));assert oldq.shape==(224,3)
 newq=random_points(2026112402,224,np.vstack([TRAIN,SCF]));dump(BASE/'development/new-kpoints.json',newq.tolist())
 blind=random_points(2026112401,1000,np.vstack([TRAIN,SCF,oldq,newq]));sealed=BASE/'sealed/new-holdout-kpoints.json';dump(sealed,blind.tolist());del blind
 reg=dict(materials={},material_order=MATERIALS,protocol_sha256=sha(HERE/'README.md'),source=load(BASE/'source.json'),search_seed=SEARCH_SEED,confirmation_seeds=SEEDS,blind=dict(seed=2026112401,count=1000,path=str(sealed),sha256=sha(sealed),reference_evaluated=False),new_development=dict(seed=2026112402,count=224,sha256=sha(BASE/'development/new-kpoints.json')),old_development_sha256=sha(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'))
 for m in MATERIALS:
  r=dict(material=m,new_material=m in NEW,eligible=False);reg['materials'][m]=r
  try:
   if m in OLD:
    src=five if m in OLD[:5] else seven;meta=src['materials'][m];pre=Path(meta['inputs']);aa={j['arm']:copy.deepcopy(j['config']) for j in src['jobs'].values() if j['material']==m and j['mesh']==16 and j['form']=='log'}
    a,b=aa['A'],aa['B'];o,n=a['common_target_offset'],a['common_target_count'];r['source']='original five' if m in OLD[:5] else 'original seven'
    for name,h in meta['input_sha256'].items():assert sha(pre/name)==h
   else:
    meta=dft['materials'][m];result=load(BASE/'dft'/m/'result.json');r['dft']=result
    if result['failed']:raise ValueError('DFT/preprocessing failed: '+result.get('error',''))
    pre=Path(result['inputs']);o,n=meta['excluded_bands'],meta['target_bands'];r['minimal_valence_rule']=dict(offset=o,target_count=n,species=meta['species']);a=b=None
   ao=AO(pre);assert not ao.spinful;en,w,checks=training(ao);nf=len(en[0]);assert o+n<=nf
   L,U=float(en[:,o:o+n].min()),float(en[:,o:o+n].max());W=U-L;assert W>0;ef=ao.ef
   gap=float(en[:,o].min()-en[:,o-1].max()) if o else None
   if m in NEW and o and gap<=1e-6:raise ValueError('No global semicore/target gap under preregistered rule')
   shells=shell_info(ao,pre);full=list(range(1,nf+1));characters=[];removed=[]
   for k,ids in shells.items():
    aow=w[np.array(ids)-1].sum(axis=0);ratio=float(aow[:o].sum()/aow.sum());characters.append(dict(shell=k,AO_columns=ids,excluded_fraction=ratio,removed=ratio>.5))
    if ratio>.5:removed+=ids
   if m in NEW:
    a=dict(calc_job='scdm_entanglement',kmesh=[16,16,1],num_wann=n,target_orbitals=full,fermi_level=ef,overlap_mode='midpoint',methods={'scdm_entanglement':True},scdm_entanglement='erfc',scdm_basis='lowdin',scdm_anchor='optimal',scdm_exclude_bands=o,scdm_mu=U,scdm_sigma=.1*W,scdm_frozen=True,scdm_frozen_prefix=0,scdm_frozen_gauge='legacy',scdm_column_pool=full,scdm_frozen_bounds=[-2.,2.],common_target_offset=o,common_target_count=n)
    pool=sorted(set(full)-set(removed));b=dict(a,num_wann=n+6,target_orbitals=pool,scdm_column_pool=pool,scdm_mu=U+.05*W,scdm_sigma=.2*W)
   for cfg in [a,b]:
    cfg.pop('mlwf_initial_global_seed',None);cfg.update(kmesh=[16,16,1],use_MLWF=True,mlwf_backend='native',spread_form='log',mlwf_seconds=600.,mlwf_iterations=10000000,mlwf_g_tol=1e-6,mlwf_f_tol=0.,mlwf_restarts=0,scdm_frozen=True,scdm_frozen_gauge='legacy',scdm_frozen_prefix=0,**{SWITCH:True})
    assert cfg['common_target_offset']==o and cfg['common_target_count']==n and cfg.get('scdm_exclude_bands',0)==o
   a['scdm_frozen_bounds']=[-2.,2.];na=dict(a,scdm_frozen_bounds=[L-.1-ef,2.])
   upper,steps,err=capacity(en,L,ef,b['num_wann']);b['scdm_frozen_bounds']=[L-.1-ef,upper if upper is not None else 3.6]
   candidates=[dict(id='new-A',config=na,error=None),dict(id='B',config=b,error=err,capacity_steps=steps)]
   for extra in [0,1,2,4,6,9]:
    for mi,mu in enumerate([U-.1*W,U+.05*W]):
     up,steps,err=capacity(en,L,ef,n+extra);cfg=dict(b,num_wann=n+extra,scdm_mu=mu,scdm_sigma=.2*W,scdm_frozen_bounds=[L-.1-ef,up if up is not None else 3.6])
     candidates.append(dict(id=f'grid-extra{extra}-mu{mi}',extra=extra,mu_index=mi,config=cfg,error=err,capacity_steps=steps))
   for c in candidates:
    cfg=c['config'];c['config_sha256']=object_sha(cfg)
    if len(cfg['scdm_column_pool'])<cfg['num_wann']:c['error']='Column pool smaller than num_wann'
    if cfg['num_wann']>nf-o:c['error']='Wannier dimension exceeds input manifold'
   controls={'start-A-standard':dict(a,spread_form='standard',mlwf_seconds=3600.),'direct-SCDM-standard':dict(a,spread_form='standard',mlwf_seconds=3600.,scdm_frozen=False)}
   q=oldq if m in OLD else newq;folder=BASE/'development'/m;folder.mkdir(parents=True,exist_ok=False)
   np.savez_compressed(folder/'spectra.npz',k=q,reference=ao.bands(q)[:,o:o+n],training_k=TRAIN,training_full=en)
   names=['hamiltonians_pred.h5','overlaps.h5','lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','element.dat','info.json']
   r.update(eligible=True,inputs=str(pre),input_sha256={name:sha(pre/name) for name in names},config=a,candidates=candidates,controls=controls,L=L,U=U,W=W,fermi_level=ef,target_offset=o,target_count=n,training_checks=checks,semicore_global_gap=gap,shell_projection=characters,development_sha256=sha(folder/'spectra.npz'))
  except Exception as e:r['failure']=str(e)
  dump(BASE/'preparation-progress.json',reg);print('registered',m,'eligible',r['eligible'],r.get('failure',''),flush=True)
 dump(BASE/'registration.json',reg);dump(HERE/'registration.json',reg)
 dump(HERE/'point-registration.json',dict(blind={k:v for k,v in reg['blind'].items() if k!='path'},new_development=reg['new_development'],old_development_sha256=reg['old_development_sha256'],protocol_sha256=reg['protocol_sha256']))
if __name__=='__main__':main()
