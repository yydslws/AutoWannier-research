"""Development-only fixed mesh comparison and saved endpoint real-space diagnostics."""
from pathlib import Path
import sys,subprocess,json,csv,os
import numpy as np
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B/'source'))
from tools.evaluation import Model,AO,read_complex
import h5py
from workflow.selection import load,dump,metrics,choose_omega,SEEDS,digest
from workflow.run import sha
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
OLD=B.parent/'no-scan-dev-20261124'

def csvwrite(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
 rows=[];decay=[];spreadrows=[];bandrows=[];pending=[];audit=[]
 fig,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
 for ax,m in zip(axes,['HfS2','HfSe2','ZrS2']):
  original=load(OLD/m/'run.json');pre=Path(original['inputs']);cached=np.load(OLD/m/'development-reference.npz');q=cached['k'];ref=cached['reference'];oldcfg=load(OLD/m/'config.json')
  common_offgrid=~np.any(np.array([np.all(np.isclose(q[:,:2]*mm,np.round(q[:,:2]*mm),atol=1e-9,rtol=0),axis=1) for mm in [16,20,24]]),axis=0)
  for f,h in original['input_sha256'].items():assert sha(pre/f)==h
  for mesh in [16,20,24]:
   out=OLD/m if mesh==16 else B/m/str(mesh)
   if not (out/'result.json').exists():pending.append(f'{m}/{mesh}');continue
   result=load(out/'result.json')
   assert [rr['seed'] for rr in result['seeds']]==SEEDS
   for rr in result['seeds']:
    seedconfig=load(Path(rr['output'])/'config.json')
    assert digest(seedconfig)==rr['config_sha256']
    assert seedconfig==dict(oldcfg,kmesh=[mesh,mesh,1],mlwf_initial_global_seed=rr['seed'])
    if not rr['failed']:
     assert all(0<=v<1e-8 for v in rr['constraints'].values())
     for f,h in rr['endpoint_sha256'].items():assert sha(Path(rr['output'])/'model'/f)==h
   idx=choose_omega(result['seeds']);assert idx==result['selected_index'];receipt=result['selected']
   if receipt is None:rows.append(dict(material=m,mesh=mesh,failed=True));continue
   endpoint=Path(receipt['output']);cfg=load(endpoint/'config.json');assert {k:v for k,v in cfg.items() if k not in ['kmesh','mlwf_initial_global_seed']}=={k:v for k,v in oldcfg.items() if k!='kmesh'}
   for f,h in receipt['endpoint_sha256'].items():assert sha(endpoint/'model'/f)==h
   model=Model(endpoint/'model',mesh=mesh);pred=model.bands(q);measured=metrics(ref,pred,original['fermi_level'])
   assert np.isclose(measured['all_target']['RMS_meV'],receipt['development']['all_target']['RMS_meV'],atol=1e-8)
   train=np.array([[i/mesh,j/mesh,0.] for i in range(mesh) for j in range(mesh)])
   with h5py.File(endpoint/'model/H_k_wann.h5') as hf:hk=read_complex(hf['H_k_wann']).transpose(0,2,1)
   eigen=np.linalg.eigvalsh((hk+hk.conj().transpose(0,2,1))/2)
   reconstruction=float(np.max(abs(model.bands(train)-eigen)));assert reconstruction<1e-9
   ao=AO(pre);o,n=original['target_offset'],original['target_count'];train_ref=ao.bands(train)[:,o:o+n]
   training_error=metrics(train_ref,eigen,original['fermi_level'])['all_target']['RMS_meV']
   for j in range(n):bandrows.append(dict(material=m,mesh=mesh,target_band=j+1,development_RMS_meV=float(np.sqrt(np.mean((1000*(pred[:,j]-ref[:,j]))**2))),training_RMS_meV=float(np.sqrt(np.mean((1000*(eigen[:,j]-train_ref[:,j]))**2)))))
   dest=B/'diagnostics'/m/str(mesh);dest.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(dest/'training-reference.npz',k=train,reference=train_ref,model_eigenvalues=eigen)
   spath=dest/'spreads.json'
   if not spath.exists():
    subprocess.run([str(Path('/home/public/dftcourse3/liwensheng/software/julia-1.10.13/bin/julia')),'--project='+str(B/'source'),str(B/'spreads.jl'),str(pre),str(endpoint/'model'),str(spath)],stdout=(dest/'spread.log').open('w'),stderr=subprocess.STDOUT,check=True)
   spread=load(spath)
   for j,(l,s) in enumerate(zip(spread['per_wannier_log_A2'],spread['per_wannier_standard_A2']),1):spreadrows.append(dict(material=m,mesh=mesh,wannier=j,log_spread_A2=l,standard_spread_A2=s))
   lat=np.loadtxt(pre/'lat.dat');recip=np.loadtxt(pre/'rlat.dat');assert np.max(abs(lat.T@recip-2*np.pi*np.eye(3)))<1e-8
   radii=np.linalg.norm(model.r@lat.T,axis=1);norm2=np.sum(abs(model.h)**2,axis=(1,2));maxabs=np.max(abs(model.h),axis=(1,2));nonzero=radii>1e-8;total=float(norm2[nonzero].sum())
   shells=np.round(radii,8);shellrows=[]
   for radius in sorted(set(shells)):
    mask=shells==radius
    row=dict(material=m,mesh=mesh,R_distance_A=float(radius),translations=int(mask.sum()),max_element_eV=float(maxabs[mask].max()),shell_frobenius_eV=float(np.sqrt(norm2[mask].sum())),tail_nonlocal_squared_fraction=float(norm2[radii>radius+1e-7].sum()/total))
    decay.append(row);shellrows.append(row)
   order=np.argsort(radii[nonzero]);rr=radii[nonzero][order];power=norm2[nonzero][order];cum=np.cumsum(power)/power.sum();r99=float(rr[np.searchsorted(cum,.99)])
   tails={f'H_tail_squared_fraction_R_gt_{radius}A':float(norm2[radii>radius].sum()/total) for radius in [10,15,20,30]}
   row=dict(material=m,mesh=mesh,failed=False,seed=receipt['seed'],converged=receipt['converged'],common_offgrid_points=int(common_offgrid.sum()),common_offgrid_target_RMS_meV=metrics(ref[common_offgrid],pred[common_offgrid],original['fermi_level'])['all_target']['RMS_meV'],development_points_on_training_grid=int(np.all(np.isclose(q[:,:2]*mesh,np.round(q[:,:2]*mesh),atol=1e-9,rtol=0),axis=1).sum()),training_target_RMS_meV=training_error,training_Fourier_reconstruction_max_eV=reconstruction,target_RMS_meV=measured['all_target']['RMS_meV'],near_RMS_meV=measured['Ef_pm2']['RMS_meV'],Omega_log_A2=spread['total_log_A2'],Omega_standard_A2=spread['total_standard_A2'],seed_target_RMS_min_meV=min(rr['development']['all_target']['RMS_meV'] for rr in result['seeds'] if not rr['failed']),seed_target_RMS_max_meV=max(rr['development']['all_target']['RMS_meV'] for rr in result['seeds'] if not rr['failed']),mean_log_A2=spread['mean_log_A2'],max_wannier_log_A2=max(spread['per_wannier_log_A2']),Omega_I_A2=spread['Omega_I_A2'],H_nonlocal_r99_A=r99,H_max_represented_distance_A=float(radii.max()),endpoint=str(endpoint),**tails)
   rows.append(row);audit.append(dict(material=m,mesh=mesh,endpoint_hash_verified=True,seed_minimum_Omega_verified=True,spread_saved_Omega_difference=spread['saved_Omega_difference'],input_sha256=original['input_sha256']))
   xx=[x['R_distance_A'] for x in shellrows if x['R_distance_A']>0];yy=[x['max_element_eV'] for x in shellrows if x['R_distance_A']>0];ax.semilogy(xx,yy,label=f'{mesh} x {mesh}')
  ax.set_title(m);ax.set_xlabel('|R| (Angstrom)');ax.grid(alpha=.25);ax.legend()
 axes[0].set_ylabel('max |H_W(R)| (eV)');fig.tight_layout();fig.savefig(B/'hopping-decay.png',dpi=180);fig.savefig(B/'hopping-decay.pdf');plt.close(fig)
 fig2,ax2=plt.subplots(1,2,figsize=(10.5,3.6))
 for m in ['HfS2','HfSe2','ZrS2']:
  rr=[r for r in rows if r['material']==m and not r.get('failed')]
  xx=[r['mesh'] for r in rr]
  ax2[0].semilogy(xx,[r['target_RMS_meV'] for r in rr],marker='o',label=m)
  ax2[1].plot(xx,[r['mean_log_A2'] for r in rr],marker='o',label=m)
 for ax in ax2:ax.set_xlabel('Training mesh side');ax.set_xticks([16,20,24]);ax.grid(alpha=.25);ax.legend()
 ax2[1].legend(loc='center left',bbox_to_anchor=(1.02,.5))
 ax2[0].set_ylabel('Development target RMS (meV)');ax2[1].set_ylabel('Mean in-plane log spread (Angstrom$^2$)')
 fig2.tight_layout();fig2.savefig(B/'mesh-convergence.png',dpi=180);fig2.savefig(B/'mesh-convergence.pdf');plt.close(fig2)
 csvwrite(B/'per-band-errors.csv',bandrows);csvwrite(B/'mesh-comparison.csv',rows);csvwrite(B/'hopping-decay.csv',decay);csvwrite(B/'per-wannier-spreads.csv',spreadrows)
 dump(B/'audit.json',dict(endpoints=audit,pending=pending,DFT_rerun=False,development_only=True,holdout_accessed=False))
 lines=['# Hf/Zr 固定不扫描配置：训练网格插值开发检验','','仅改变训练网格；H(R)/S(R)、物理Ef、目标13带、μ/σ、列池、冻结上下限、优化预算与四种子均固定。16网格复用原四种子，20/24各独立四种子，按最小有限Ω选端点。每材料使用相同原224开发点，不读取留出。','', '|材料|网格|训练目标 RMS meV|开发目标 RMS meV|共同离网格 RMS meV|Ef±2 RMS meV|Ωlog总展宽 Å²|Ωstandard总展宽 Å²|平均log展宽 Å²|最大单WF log展宽 Å²|收敛|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
 for x in rows:
  if x.get('failed'):lines.append(f"|{x['material']}|{x['mesh']}|失败|||||||");continue
  lines.append(f"|{x['material']}|{x['mesh']}²|{x['training_target_RMS_meV']:.6f}|{x['target_RMS_meV']:.6f}|{x['common_offgrid_target_RMS_meV']:.6f}|{x['near_RMS_meV']:.6f}|{x['Omega_log_A2']:.6f}|{x['Omega_standard_A2']:.6f}|{x['mean_log_A2']:.6f}|{x['max_wannier_log_A2']:.6f}|{x['converged']}|")
 lines+=['','HfS2/ZrS2原224开发点各有3点落在16/20训练网格、4点落在24网格；因此另列统一排除三个网格全部训练点后的共同220点RMS，HfSe2全部224点均离网格。此列不参与端点选择。训练RMS是所选子空间在训练点的谱误差，开发RMS同时包含子空间与插值误差；逐带两项误差见`per-band-errors.csv`，四种子开发误差范围保存在`mesh-comparison.csv`，仅用于核对优化变化，不按误差挑种子。所有训练点均验证傅里叶重建H_W(k)谱误差<1e−9 eV。展宽使用模型原midpoint重叠与原有限网格近邻差分，逐WF同时计算平面内log与standard离散定义；不是连续实空间积分的精确二阶矩。log总和与已存优化Ω逐端点核验，`per-wannier-spreads.csv`列每条WF。','', '|材料|网格|非局域H平方范数99%半径 Å|R>10Å尾部份额|R>20Å尾部份额|','|---|---|---:|---:|---:|']
 for x in rows:
  if not x.get('failed'):lines.append(f"|{x['material']}|{x['mesh']}²|{x['H_nonlocal_r99_A']:.3f}|{100*x['H_tail_squared_fraction_R_gt_10A']:.5f}%|{100*x['H_tail_squared_fraction_R_gt_20A']:.5f}%|")
 lines+=['','H_W(R)由选定端点H_W(k)逆离散傅里叶得到，与评分插值使用同一偶数网格边界对称分配。距离为晶胞平移|A R|（Å），未加WF中心差；按距离壳层列最大矩阵元、壳层Frobenius范数、累计尾部平方范数。尾部分母排除R=0避免onsite能量主导；有限周期网格有混叠，边界小幅度不等于无限实空间的严格渐近衰减。','', '![Grid convergence](mesh-convergence.png)','','![Hopping decay](hopping-decay.png)','', '待完成：'+(', '.join(pending) or '无'),'','服务器完整原件：`'+str(B)+'`。']
 (B/'README.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
 if ('--require-complete' in sys.argv or os.environ.get('PBS_JOBNAME')=='mesh-report') and pending:raise RuntimeError('Incomplete mesh jobs; do not release holdout scoring')
if __name__=='__main__':main()
