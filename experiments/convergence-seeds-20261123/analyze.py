"""Additional development-only endpoint audit and scientific figures."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 assert (BASE/'complete.json').exists()
 reg=load(HERE/'registration.json');source=load(BASE/'source.json');archived=Path(source['root'])
 assert sha(archived/'experiments/convergence-seeds-20261123/registration.json')==source['registration_sha256']==sha(HERE/'registration.json')
 for p,h in reg['solver_sha256'].items():assert sha(archived/p)==h
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained');audits={}
 for m,ax in zip(MATERIALS,axes.flat):
  rows=load(BASE/'complete'/f'{m}.json')['rows'];assert len(rows)==14
  assert sha(BASE/'development'/m/'spectra.npz')==reg['materials'][m]['development_sha256']
  for name,h in reg['materials'][m]['input_sha256'].items():assert sha(Path(reg['materials'][m]['inputs'])/name)==h
  with np.load(BASE/'development'/m/'spectra.npz') as d:assert d['k'].shape==(224,3) and d['reference'].shape[0]==224
  for r in rows:
   out=BASE/'runs'/m/r['arm']/str(r['seed']);cfg=load(out/'config.json');assert config_sha(cfg)==r['config_sha256']
   assert cfg['mlwf_initial_global_seed']==r['seed']
   original=reg['materials'][m]['config'];changed={k for k in set(cfg)|set(original) if cfg.get(k)!=original.get(k)}
   allowed={'mlwf_initial_global_seed','mlwf_backend','mlwf_seconds','mlwf_wannier_seconds','mlwf_wannier_iterations'}
   assert changed<=allowed,(m,r['arm'],changed)
   if not r['failed']:
    assert all(sha(out/'model'/n)==h for n,h in r['endpoint_sha256'].items())
    assert r['converged']==(r['gradient']<=cfg['mlwf_g_tol'])
    assert all(0<=v<1e-8 for v in r['constraints'].values())
    assert len(r['backend_attempts'])==1 and r['backend_attempts'][0]['backend']==cfg['mlwf_backend']
  points=[r for r in rows if r['arm']=='native600' and not r['failed']]
  for r in points:
   ax.scatter(r['Omega_log'],r['metrics']['all_target']['RMS_meV'],color='#1761a0' if r['converged'] else '#c85b2c',marker='o' if r['converged'] else 'x',s=48)
  pick=min(points,key=lambda r:r['Omega_log']);best=min(points,key=lambda r:r['metrics']['all_target']['RMS_meV'])
  ax.scatter(pick['Omega_log'],pick['metrics']['all_target']['RMS_meV'],s=160,facecolors='none',edgecolors='#148c4c',linewidths=2,zorder=4)
  ax.scatter(best['Omega_log'],best['metrics']['all_target']['RMS_meV'],s=160,marker='*',color='#922a8c',zorder=5)
  ax.set_title(m+' (native 600 s)');ax.set_xlabel('Final Ω (log objective)');ax.set_ylabel('Development RMS (meV)');ax.grid(alpha=.2)
  audits[m]=dict(receipts=len(rows),successful=sum(not r['failed'] for r in rows),hashes_verified=True,paired_configs_verified=True)
 axes.flat[-1].axis('off');axes.flat[-1].text(0,1,'Eight seeds per material\n\nBlue circle: projected gradient ≤ 1e−6\nOrange cross: not converged\n\nGreen ring: minimum Ω choice\nPurple star: minimum dev error choice\n\nEach panel has independent axes.\n\nDevelopment points only; no holdout.',va='top',fontsize=12)
 fig.suptitle('Can final spread identify the lower-error seed?',fontsize=16);fig.savefig(BASE/'Omega-vs-development.png',dpi=180);plt.close(fig)
 diagnosis=load(BASE/'GaSe-diagnosis.json')
 for arm in ['original_A','lower_extended_A']:
  rows=diagnosis[arm]['rows'];assert len(rows)==256
  for r in rows:
   i=r['k_index']-1;assert np.allclose(r['k_fractional'],[i//16/16,(i%16)/16,0.])
   for key in ['raw_selected_columns','projected_completion','alignment','frozen_rows_selected_columns']:
    if key in r:
     z=r[key];assert z['rank']==sum(np.asarray(z['singular_values'])>z['threshold'])
   if r['failure']=='frozen_alignment_rank':assert r['original_rejected'] and r['frozen_count']<=r['num_wann'] and r['raw_selected_columns']['rank']==16 and r['alignment']['rank']==15
 dump(BASE/'endpoint-audit.json',dict(materials=audits,GaSe_rank_audit=True,holdout_accessed=False,source_commit=source['commit'],registration_sha256=sha(HERE/'registration.json')))
def findings():
 summary=load(BASE/'summary.json')
 lines=['# 开发集实验结论','', '仅评估固定的 224 个开发点；没有进行留出点评估。配置按既有单种子开发集选择记录冻结。后端入口补齐了倒格矢和 k 网格参数，代码版本因此改变，native 600 s 的 8 个种子全部重跑；旧结果单独列为历史参考。','',
 '## 收敛','', '每格为“收敛数/3；平均 MLWF 秒数；平均开发集 RMS（meV）”。以投影梯度无穷范数 ≤1e-6 判定收敛，不能用优化器停止标记替代。计时为 MLWF 调用的实际墙钟时间，包含首次编译等开销，可能略超过配置的优化时间预算。','',
 '|材料|native 600 s|native 3600 s|LBFGS 600 s|','|---|---|---|---|']
 for m in MATERIALS:
  cells=[]
  for arm in ['native600','native3600','lbfgs600']:
   r=summary[m][arm];cells.append(f"{r['converged']}/3；{r['mean_mlwf_seconds']:.1f} s；{r['mean_dev_RMS']:.5f}")
  lines.append('|'+ '|'.join([m]+cells)+'|')
 lines +=['', 'hBN 的 native 配对种子在 600/3600 s 下得到相同误差；LBFGS 将其中约 48.85 meV 的坏解变为约 7.23 meV。收敛和插值误差是两个不同指标：通过梯度阈值并不能保证得到误差最小的解。','',
 '## 8 种子挑选','', '|材料|最小 Ω 的开发集 RMS|最小开发集 RMS|差值（meV）|native 收敛数/8|','|---|---:|---:|---:|---:|']
 for m in MATERIALS:
  r=summary[m]['stability'];rows=load(BASE/'complete'/f'{m}.json')['rows'];n=sum(x['converged'] for x in rows if x['arm']=='native600')
  lines.append(f"|{m}|{r['min_Omega_dev_RMS']:.6f}|{r['min_dev_RMS']:.6f}|{r['selection_regret_meV']:.6f}|{n}/8|")
 lines +=['', '这 5 个配置中，最小 Ω 挑选均未选到最小开发集误差。hBN 两个较差端点的 Ω 较大，但好解内部的 Ω 顺序并不等于误差顺序；SnS2 也有明显反例。因此 Ω 可提供部分线索，不能作为开发集误差的可靠替代。最小开发集误差挑选是同一开发集上的 oracle，不能解释为泛化误差。HfS2、GaS 的 8 个 native 600 s 端点均未达到收敛阈值，对它们的 Ω 排序是在截断端点上比较，不能据此认定是已收敛局部极小之间的差异。','',
 '## GaSe A：仅诊断','', '不是冻结态数超过 nw，也不是原始选中的 AO 列已线性相关。原 A 的冻结态数范围为 0–7，扩展下界后的范围为 9–11，均小于 nw=16；原始选列矩阵秩均为 16。失败发生在冻结完成子空间中的对齐矩阵 Q′X：其数值秩为 15，最小奇异值低于原求解器 1e-12×max(1,smax) 的阈值。没有修改阈值、选列、窗口或模型。','',
 '原 A 的失败 k 点（一基编号，分数坐标）：115=(0.4375, 0.125, 0)，159=(0.5625, 0.875, 0)。扩展下界后为 100、115、116、158、159、174；完整坐标、奇异值谱及原函数逐点拒绝验证见 GaSe-diagnosis.json。','',
 '101 项针对性测试通过。endpoint-audit.json 核验全部新端点的配置差异、输入/输出哈希、约束和收敛判据，并独立核对 GaSe 的逐 k 点秩与编号。详细结果及历史参考见 RESULTS.md；全部种子回执见 receipts.json.gz；散点图见 Omega-vs-development.png。']
 (BASE/'FINDINGS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 main()
 findings()

