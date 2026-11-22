"""Persist all candidates and source-only seven-material configurations."""
from common import *
import copy,shutil
FIVE=Path(os.environ['AW_DATA'])/'meta-agent-five-20261122'
SEVEN=['ZrS2','MoTe2','MoS2','SnSe2','ZrSe2','InSe','GaSe']

def candidates(r,b,energies,index):
 n=r['config']['common_target_count'];ef=r['physical_Ef'];lower=r['L']-.1-ef
 grid=[]
 for extra in [0,1,2,4,6,9]:
  for mu in [r['U']-.1*r['W'],r['U']+.05*r['W']]:
   c=copy.deepcopy(r['configs']['B']);upper=3.6;steps=0;error=None
   while np.max(((energies>=r['L']-.1)&(energies<=ef+upper)).sum(axis=1))>n+extra:
    steps+=1;upper=3.6-.2*steps
    if ef+upper<=r['L']-.1:error='No nonempty capacity-feasible frozen window';break
   c.update(num_wann=n+extra,scdm_mu=mu,scdm_sigma=.2*r['W'],scdm_frozen_bounds=[lower,upper])
   if len(c['scdm_column_pool'])<n+extra:error='B column pool smaller than num_wann'
   grid.append(dict(config=c,error=error,capacity_steps=steps))
 rng=np.random.default_rng(2026112300+index);local=[];basepool=set(b['scdm_column_pool'])
 for i in range(12):
  extra=int(rng.integers(0,13));feasible=[]
  for k,ids in r['shells'].items():
   assert set(ids)<=basepool or not set(ids)&basepool
   pool=basepool.symmetric_difference(ids)
   if len(pool)>=n+extra:feasible.append((k,sorted(pool)))
  if feasible:k,pool=feasible[int(rng.integers(len(feasible)))];error=None
  else:k=None;pool=sorted(basepool);error='No single-shell toggle has enough columns'
  fm,fs,du=float(rng.uniform(.5,2)),float(rng.uniform(.5,2)),float(rng.uniform(-2,2))
  c=copy.deepcopy(b);c.update(num_wann=n+extra,scdm_column_pool=pool,target_orbitals=pool,scdm_mu=b['scdm_mu']*fm,scdm_sigma=b['scdm_sigma']*fs,scdm_frozen_bounds=[b['scdm_frozen_bounds'][0],b['scdm_frozen_bounds'][1]+du])
  local.append(dict(config=c,error=error,toggled_shell=k,mu_factor=fm,sigma_factor=fs,upper_delta=du))
 return dict(G=grid,J=local)

def main():
 BASE.mkdir(exist_ok=False)
 source=load(FIVE/'source.json');oldhere=Path(source['root'])/'experiments/meta-agent-five-20261122';old=load(oldhere/'registration.json')
 reg=dict(materials=copy.deepcopy(old['materials']),seven={},protocol_sha256=sha(HERE/'README.md'),solver_file_sha256=old['solver_file_sha256'],prior_root=str(FIVE),prior_source=source,prior_blind_file=str(oldhere/'blind-kpoints.json'),prior_blind_sha256=old['blind']['sha256'],prior_summary_sha256=sha(FIVE/'summary.json'),development_sha256=old['development_sha256'])
 for i,m in enumerate(MATERIALS):
  r=reg['materials'][m];verify_source=r['inputs']
  for name,h in r['input_sha256'].items():assert sha(Path(verify_source)/name)==h
  dest=BASE/'metadata'/m;dest.mkdir(parents=True);shutil.copyfile(FIVE/'metadata'/m/'spectra.npz',dest/'spectra.npz')
  b=load(FIVE/'baselines'/m/'complete.json');r['baseline']=b
  with np.load(dest/'spectra.npz') as d:r['candidates']=candidates(r,b['config'],d['training_full'],i)
  assert all(len(v)==12 for v in r['candidates'].values())
 olddev=Path(os.environ['AW_DATA'])/'development-selection-20261122/development-results.json';dev=load(olddev);assert dev['complete']
 sources={k:Path(os.environ['AW_DATA'])/v for k,v in dict(existing='spread-form-formal-20261121',seven='plus-six-gate-seven-20261122').items()}
 regs={k:load(p/'registration.json') for k,p in sources.items()}
 q=np.array(load(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'))
 for m in SEVEN:
  which=next(k for k,v in regs.items() if m in v['materials']);original=regs[which];meta=copy.deepcopy(original['materials'][m]);jobs={}
  selected={k:j for k,j in original['jobs'].items() if j['material']==m and j['arm']=='A' and j['mesh']==16 and j['form']=='log'}
  assert len(selected)==3
  cfg=next(iter(selected.values()))['config'];ao=AO(meta['inputs']);o,n=cfg['common_target_offset'],cfg['common_target_count'];train=np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)]);L=float(ao.bands(train)[:,o:o+n].min());lower=L-.1-ao.ef
  files={};oldrows=[]
  for key,j in selected.items():
   job=copy.deepcopy(j);job['config']['scdm_frozen_bounds']=[lower,2.];assert j['config']['scdm_frozen_bounds']==[-2.,2.]
   assert all(job['config'][k]==j['config'][k] for k in j['config'] if k!='scdm_frozen_bounds');jobs[key]=job
   p=sources[which]/'runs'/key
   for f in p.iterdir():
    if f.suffix in ['.json','.h5']:files[str(f)]=sha(f)
   row=next(x for x in dev['rows'] if x['source']==which and x['key']==key);oldrows.append(row)
  folder=BASE/'seven'/m;folder.mkdir(parents=True)
  for name in ['solve.jl','log-objective.jl']:shutil.copyfile(sources[which]/name,folder/name)
  local=dict(materials={m:meta},jobs=jobs,original_solver=original['original_solver'],seeds=sorted(j['seed'] for j in jobs.values()))
  dump(folder/'registration.json',local)
  np.savez_compressed(folder/'development.npz',k=q,reference=ao.bands(q)[:,o:o+n])
  solver=Path(original['original_solver']);solverhash={str(p):sha(p) for p in solver.rglob('*.jl')}
  reg['seven'][m]=dict(folder=str(folder),L=L,lower_relative=lower,source=str(sources[which]),source_registration_sha256=sha(sources[which]/'registration.json'),old_rows=oldrows,old_endpoint_hashes=files,solver_hashes=solverhash,wrapper_sha256={name:sha(folder/name) for name in ['solve.jl','log-objective.jl','registration.json','development.npz']})
 reg['old_development_file']=str(olddev);reg['old_development_sha256']=sha(olddev)
 dump(HERE/'registration.json',reg)
 print('Registered 120 candidate configs and 21 paired-seed window checks; no solver evaluations or holdout reads.')
if __name__=='__main__':main()
