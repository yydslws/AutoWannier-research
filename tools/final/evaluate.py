"""Read-only unified evaluation. Write only the explicitly supplied new output."""
from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np,h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation import AO,Model,eta,extrema,curvature

def load(p):return json.loads(Path(p).read_text())
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def convergence(report,config):
 g=report.get('gradient_inf',report.get('MLWF_projected_gradient_inf',report.get('gradient_norm')))
 s=report.get('disentangle',report.get('SMV',{})).get('projector_residual')
 gt=config.get('mlwf_g_tol');st=config.get('disentangle_tol')
 sub_perf=bool(report.get('subspace_opt_performed',False))
 sub_g=report.get('subspace_opt_projected_gradient_inf') if sub_perf else None
 post_g=report.get('post_mlwf_projected_gradient_inf') if report.get('post_mlwf_performed') else None
 ratios=[]
 if g is not None and gt is not None:ratios.append(abs(g)/gt)
 else:return dict(category='未知',gradient=g,gradient_threshold=gt,smv=s,smv_threshold=st)
 if sub_g is not None:ratios.append(abs(sub_g)/gt)
 if post_g is not None:ratios.append(abs(post_g)/gt)
 if s is not None:
  if st is None:return dict(category='未知',gradient=g,gradient_threshold=gt,smv=s,smv_threshold=st)
  ratios.append(abs(s)/st)
 out=dict(category='梯度达到阈值' if max(ratios)<=1 else '在10倍阈值内' if max(ratios)<=10 else '仅函数值停止变化或到上限',gradient=g,gradient_threshold=gt,smv=s,smv_threshold=st,stop=report.get('stop_audit',report.get('backend_attempts')))
 if sub_perf or report.get('convergence_stages') is not None:
  out.update(
   subspace_opt_performed=sub_perf,
   subspace_opt_converged=report.get('subspace_opt_converged'),
   subspace_opt_gradient=sub_g,
   post_mlwf_performed=bool(report.get('post_mlwf_performed',False)),
   post_mlwf_converged=report.get('post_mlwf_converged'),
   post_mlwf_gradient=post_g,
   convergence_stages=report.get('convergence_stages'),
  )
 return out
def stats(error,mask=None):
 x=error if mask is None else error[mask]
 return dict(RMS_meV=float(np.sqrt(np.mean(x*x))) if x.size else None,max_meV=float(np.max(abs(x))) if x.size else None,count=int(x.size))
def evaluate(c):
 pre=Path(c['pre']);out=Path(c['model']);ao=AO(pre);mesh=c.get('mesh',12)
 report=load(c['report']) if c.get('report') else {}
 config=c.get('config',{});config=load(config) if isinstance(config,str) else config
 filename=c.get('filename','H_k_wann.h5');key=c.get('key','H_k_wann')
 if c.get('exported',False):
  sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'verify'))
  from evaluate import Exported
  model=Exported(out/filename)
 else:model=Model(out,filename=filename,key=key,mesh=mesh)
 offset=c['offset'];model_nw=model.h.shape[-1];nw=config.get('common_target_count',model_nw)
 if type(nw) is not int or not 0<nw<=model_nw:raise ValueError('Invalid fixed target count')
 if 'common_target_offset' in config and offset!=config['common_target_offset']:raise ValueError('Offset differs from fixed target')
 occupied=c['occupied'];ks=np.array(c['ks']);ref=ao.bands(ks)[:,offset:offset+nw];pred=model.bands(ks)[:,:nw]
 if ref.shape!=pred.shape:raise ValueError(f'target shape {ref.shape} != model {pred.shape}')
 re=extrema(ao,occupied-1,occupied);cut=re[0]['energy_eV']+2
 error=1000*(pred-ref);r=dict(all_target=stats(error),Ef_pm2=stats(error,abs(ref-ao.ef)<=2),outside_Ef_pm2=stats(error,abs(ref-ao.ef)>2),eta2_meV=eta(ref,pred,cut),energy_reference_eV=cut-2,physical_Ef_eV=ao.ef,eta2_cut_eV=cut,eta2_at_physical_Ef_meV=eta(ref,pred,ao.ef+2),reference_extrema=re,reference_gap_eV=re[1]['energy_eV']-re[0]['energy_eV'],convergence=convergence(report,config),Omega=report.get('Omega'),mesh=mesh,offset=offset,nw=nw,model_nw=model_nw)
 wr=report.get('windows',{}).get('energy_reference_eV')
 if wr is not None:r['eta2_at_legacy_window_reference_meV']=eta(ref,pred,wr+2)
 iv=occupied-offset-1
 if 0<=iv<nw-1:
  me=extrema(model,iv,iv+1);r['model_extrema']=me;r['model_gap_eV']=me[1]['energy_eV']-me[0]['energy_eV'];r['gap_error_meV']=1000*abs(r['model_gap_eV']-r['reference_gap_eV'])
  rc=[curvature(ao,b,x['k'],ao.B) for b,x in zip([occupied-1,occupied],re)];mc=[curvature(model,b,x['k'],ao.B) for b,x in zip([iv,iv+1],me)]
  r.update(reference_curvatures=rc,model_curvatures=mc,mass_relative_errors=[[abs(y/x-1) if x is not None and y is not None and x else None for x,y in zip(a['0.0025']['signed_mass_m_e'],b['0.0025']['signed_mass_m_e'])] for a,b in zip(rc,mc)])
 else:r.update(gap_error_meV=None,mass_relative_errors=None,gap_note='不适用：目标不含两个带边')
 files=[pre/n for n in ['hamiltonians_pred.h5','overlaps.h5','info.json','rlat.dat','lat.dat']]+[out/filename]
 if (out/'S_k_wann.h5').exists():files.append(out/'S_k_wann.h5')
 if c.get('report'):files.append(Path(c['report']))
 if ao.spinful:
  pred_neg=model.bands(-ks)[:,:nw];ref_neg=ao.bands(-ks)[:,offset:offset+nw]
  m_dims=model.mesh if hasattr(model,'mesh') else (int(mesh),int(mesh),1) if isinstance(mesh,int) else tuple(int(x) for x in mesh)
  trims=np.array(list(itertools.product([0.0,0.5],[0.0,0.5],[0.0,0.5] if m_dims[2]>1 else [0.0])))
  et=model.bands(trims)[:,:nw]
  trim_split=float(1000.0*np.max(np.abs(et[:,1::2]-et[:,0::2]))) if nw>=2 else 0.0
  r['soc_trs_audit']=dict(
   spinful=True,
   trs_optimization_constrained=report.get('trs_optimization_constrained',False),
   kramers_trim_max_splitting_meV=trim_split,
   trs_k_minus_k_offgrid_max_diff_meV=float(1000.0*np.max(np.abs(pred-pred_neg))),
   trs_reference_k_minus_k_max_diff_meV=float(1000.0*np.max(np.abs(ref-ref_neg))),
   offgrid_points_checked=int(len(ks)),
  )
 r.update(evaluation_complete=True,evaluator_sha256=digest(__file__),input_sha256={str(p):digest(p) for p in files},configuration=c)
 return r
if __name__=='__main__':
 c=load(sys.argv[1]);r=evaluate(c);p=Path(sys.argv[2]);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({k:r[k] for k in ['all_target','Ef_pm2','eta2_meV','convergence']}))
