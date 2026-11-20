"""Predeclared fixed rule: training-only preparation, development-only scoring."""
import os,sys,json,time,subprocess,hashlib,concurrent.futures
from pathlib import Path
import numpy as np,scipy.linalg as la
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
BASE=Path(os.environ['AW_DATA'])/'auto-rule-dev-20261120'
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
import h5py
MATERIALS={'ZrS2':(4,14),'GaS':(12,16),'MoTe2':(16,11),'MoS2':(6,11),'SnSe2':(5,12)}
SEEDS=[2026111921,2026111922,2026111923]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def points(mesh):return np.array([[i/mesh,j/mesh,0.] for i in range(mesh) for j in range(mesh)])
def prepare():
 assert not (HERE/'registration.json').exists()
 regs={};old=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
 for m,(offset,n) in MATERIALS.items():
  source=old/'runs'/m/'frozen/config.json';cfg=json.loads(source.read_text());inp=Path(os.environ['AW_DATA'])/('meta-agent/inputs/GaS' if m=='GaS' else 'scdm-entanglement/inputs/'+m) if m in ['GaS','ZrS2','MoTe2'] else old/'incoming'/m
  ao=AO(inp);assert cfg['num_wann']==n and cfg['scdm_exclude_bands']==offset
  shell={};index=1
  for el,tt in zip(np.loadtxt(inp/'element.dat',dtype=int),ao.types):
   radial={}
   for l in tt:
    radial[l]=radial.get(l,0)+1;key=f'Z{el}-l{l}-r{radial[l]}';shell.setdefault(key,[]).extend(range(index,index+2*l+1));index+=2*l+1
  full=list(range(1,index));common=dict(cfg,use_MLWF=True,mlwf_seconds=600.,mlwf_iterations=10000000,mlwf_g_tol=1e-6,mlwf_f_tol=0.,mlwf_restarts=0,mlwf_backend='native',common_target_offset=offset,common_target_count=n,scdm_frozen_prefix=0,scdm_column_pool=cfg.get('scdm_column_pool',full),scdm_frozen_bounds=cfg.get('scdm_frozen_bounds',[-2.,2.]))
  if m=='GaS':
   r0=json.loads((ROOT/'experiments/gas-shell-ablation/results.json').read_text())['registration']['configs']['R0']
   for k in ['num_wann','scdm_mu','scdm_sigma','scdm_frozen_bounds','scdm_column_pool']:assert common[k]==r0[k],k
  mat=dict(inputs=str(inp),source_config=str(source),source_sha256=sha(source),input_sha256={f:sha(inp/f) for f in ['hamiltonians_pred.h5','overlaps.h5','lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','element.dat','info.json']},shells=shell,grids={})
  for mesh in [12,16]:
   q=points(mesh);energies=[];projection=np.zeros((len(shell),len(full)))
   for k in q:
    phase=np.exp(2j*np.pi*ao.r@k);h=np.einsum('r,rij->ij',phase,ao.h);s=np.einsum('r,rij->ij',phase,ao.s);s=(s+s.conj().T)/2;e,c=la.eigh((h+h.conj().T)/2,s);sv,su=la.eigh(s);assert sv.min()>0;w=abs((su*np.sqrt(sv))@su.conj().T@c)**2
    assert np.max(abs(w.sum(axis=0)-1))<1e-9
    for j,ids in enumerate(shell.values()):projection[j]+=w[np.array(ids)-1].sum(axis=0)
    energies.append(e)
   en=np.array(energies);projection/=len(q);removed=[];character=[]
   for (key,ids),w in zip(shell.items(),projection):
    ratio=float(w[:offset].sum()/w.sum());drop=ratio>.5
    character.append(dict(shell=key,AO_columns=ids,excluded_sum=float(w[:offset].sum()),target_sum=float(w[offset:offset+n].sum()),above_sum=float(w[offset+n:].sum()),all_sum=float(w.sum()),excluded_fraction=ratio,removed=drop,target_per_band=w[offset:offset+n].tolist()))
    if drop:removed.append(key)
   pool=sorted(set(full)-{i for key in removed for i in shell[key]});L=float(en[:,offset:offset+n].min());U=float(en[:,offset:offset+n].max());W=U-L;nw=n+6;upper=3.6;trajectory=[]
   while True:
    counts=((en>=L-.1)&(en<=ao.ef+upper)).sum(axis=1);trajectory.append(dict(upper_relative_eV=upper,min_count=int(counts.min()),max_count=int(counts.max())))
    if counts.max()<=nw:break
    upper=3.6-.2*len(trajectory)
    if ao.ef+upper<=L-.1:raise ValueError('No valid frozen window')
   a=dict(common,kmesh=[mesh,mesh,1]);b=dict(a,num_wann=nw,target_orbitals=pool,scdm_column_pool=pool,scdm_entanglement='erfc',scdm_mu=U+.05*W,scdm_sigma=.2*W,scdm_frozen_bounds=[L-.1-ao.ef,upper])
   mat['grids'][str(mesh)]=dict(A=a,B=b,L_eV=L,U_eV=U,W_eV=W,removed_shells=removed,shell_projection=character,upper_adjustment=trajectory,B_frozen_counts_each_k=counts.tolist(),final_upper_absolute_eV=ao.ef+upper,final_upper_relative_eV=upper)
  regs[m]=mat;print('prepared',m,flush=True)
 dump(HERE/'registration.json',dict(materials=regs,seeds=SEEDS,development_only=True,development_sha256=sha(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'),summary_sha256=sha(HERE/'SUMMARY.md'),solver_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
def solve(m,mesh,arm,seed):
 reg=json.loads((HERE/'registration.json').read_text());r=reg['materials'][m];cfg=dict(r['grids'][str(mesh)][arm],mlwf_initial_global_seed=seed);out=BASE/'runs'/m/str(mesh)/arm/str(seed);out.mkdir(parents=True,exist_ok=False)
 for f,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/f)==h
 dump(out/'config.json',cfg);start=time.monotonic()
 with (out/'solve.log').open('w') as log:
  try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'experiments/meta-agent-fair-20261120/timed-solve.jl'),'--config',str(out/'config.json'),'--deeph_dir',r['inputs'],'--scdm_dir',str(out)],stdout=log,stderr=subprocess.STDOUT,timeout=1800,env=dict(os.environ,AW_TIMING_FILE=str(out/'timing.json'))).returncode
  except subprocess.TimeoutExpired:rc=124
 receipt=dict(material=m,mesh=mesh,arm=arm,seed=seed,failed=rc!=0,returncode=rc,process_seconds=time.monotonic()-start,process_timeout=1800,MLWF_budget=600)
 if rc==0:
  try:
   report=json.loads((out/'disentangle-report.json').read_text())
   for k in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:assert np.isfinite(report[k]) and 0<=report[k]<1e-8
   q=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()));assert sha(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json')==reg['development_sha256'];o,n=MATERIALS[m];ao=AO(r['inputs']);model=Model(out,mesh=mesh);metric=metrics(ao.bands(q)[:,o:o+n],model.bands(q)[:,:n],ao.ef)
   with h5py.File(out/'H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
   check=float(np.max(abs(model.bands(points(mesh))-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))));assert check<1e-9
   cnt=[v['frozen_count'] for v in report['scdm']['frozen']]
   receipt.update(metrics=metric,Omega=report['Omega'],gradient=report['MLWF_projected_gradient_inf'],converged=report['MLWF_converged'],MLWF_seconds=report['MLWF_seconds'],iterations=report['MLWF_iterations_actual'],stop=report['MLWF_stop_reason'],frozen_min=min(cnt),frozen_max=max(cnt),training_roundtrip_error_eV=check)
  except Exception as e:receipt.update(failed=True,error=str(e))
 else:receipt['failure_excerpt']=(out/'solve.log').read_text(errors='replace')[-2400:]
 dump(out/'receipt.json',receipt);print(m,mesh,arm,seed,receipt['failed'],flush=True)
def run(m,mesh):
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(lambda x:solve(m,mesh,*x),[(a,s) for a in ['A','B'] for s in SEEDS]))
if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else run(sys.argv[1],int(sys.argv[2]))
