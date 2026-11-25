"""Audit and summarize the MoTe2 development-only fixed-config K test."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.mote2_k_hypothesis import report
from workflow.selection import load,dump,SEEDS
from workflow.run import sha
from tools.evaluation import Model,read_complex
import h5py

def main(out):
    report(out);reg=load(out/'registration.json');a=load(out/'analysis.json')
    fmt=lambda v:'NA' if v is None else f'{v:.10g}'
    lines=['# MoTe₂ K 点假设检验（仅开发集）','',
      '固定13带（PAO 15–27）、final24的μ/σ、冻结参数、log MLWF、梯度阈值1e−6、3600秒优化时限。网格对照仅改变kmesh。每配置全新SCDM及原四种子2026112211/12/13、2026112314；按最小有限Ω端点选择，有限未收敛端点保留。使用原224点开发集；未读取任何留出点或留出评分。',
      '',f'已返回 {len(a["seeds"])}/28 次。',
      '', '|阶段|网格|含K|最小Ω种子|Ω|开发全目标RMS meV|开发Ef±2 RMS meV|收敛|',
      '|---|---|---|---|---:|---:|---:|---|']
    for r in a['selected']:
        lines.append('|'+ '|'.join(str(r[k]) if k in ['arm','mesh','contains_K','seed','converged'] else fmt(r[k]) for k in ['arm','mesh','contains_K','seed','Omega','target_RMS_meV','Ef_pm2_RMS_meV','converged'])+'|')
    audits=[]
    for r in a['selected']:
        p=out/r['arm']/str(r['mesh'])/str(r['seed']);rec=load(p/'receipt.json');cfg=load(p/'config.json')
        expected=dict(reg['config'],kmesh=[r['mesh'],r['mesh'],1],mlwf_initial_global_seed=r['seed'])
        if r['arm']=='anchor':
            ar=load(out/'anchor-audit.json')['selected'];expected.update(scdm_fixed_anchor_index=ar['anchor_index'],scdm_fixed_columns=ar['columns'])
        assert cfg==expected
        for name,h in rec['endpoint_sha256'].items():assert sha(p/'model'/name)==h
        n=r['mesh'];q=np.array([[i/n,j/n,0.] for i in range(n) for j in range(n)])
        with h5py.File(p/'model/H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
        direct=np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2)
        interpolated=Model(p/'model',mesh=n).bands(q)
        delta=float(np.max(abs(direct-interpolated)));assert delta<1e-9
        audits.append(dict(arm=r['arm'],mesh=n,seed=r['seed'],training_fourier_max_difference_eV=delta,projection_min_singular=float(np.sqrt(min(min(v) for v in load(p/'model/disentangle-report.json')['scdm']['gram_eigenvalues']))),alignment_min_singular=min(v['gauge_min_singular'] for v in load(p/'model/disentangle-report.json')['scdm']['frozen'])))
    dump(out/'selected-endpoint-audit.json',audits)
    if audits:
        lines+=['','投影与冻结对齐条件数核验（选中端点）：','','|阶段|网格|投影 min σ|冻结对齐 min σ|','|---|---|---:|---:|']
        for row in audits:lines.append(f"|{row['arm']}|{row['mesh']}|{fmt(row['projection_min_singular'])}|{fmt(row['alignment_min_singular'])}|")
    mesh={r['mesh']:r for r in a['selected'] if r['arm']=='mesh'}
    if 16 in mesh and 24 in mesh:
        x,y=mesh[16],mesh[24]
        lines+=['','## 同参数16×16与24×24端点Ω','',f'16×16：Ω={fmt(x["Omega"])}；24×24：Ω={fmt(y["Omega"])}；ΔΩ(24−16)={fmt(y["Omega"]-x["Omega"])}。两个值分别由各自四种子的最小有限Ω选出。']
    old=reg['historical16'];new=next(r for r in reg['baseline24'] if r['seed']==2026112211)
    lines+=['',f'历史同13带16×16已选端点Ω={fmt(old["Omega"])}，历史24×24已选端点Ω={fmt(new["Omega"])}。历史二者μ/σ不同，因此上面的新16×16才是固定其余参数的严格对照。']
    ar=load(out/'anchor-audit.json') if (out/'anchor-audit.json').exists() else None
    if ar:
        assert ar['points']==576 and ar['K_indices']==[201,401] and ar['matches_existing_solver']
        s=ar['selected'];lines+=['','## 论文锚点判据复算','',
          '对每个训练点QR产生的候选有序AO列，显式计算全24×24网格576点上的 min λ_min(Ξ†Ξ)，Ξ为加权Löwdin本征态伴随矩阵限制到这些AO列。遍历整个BZ网格，包含K=(1/3,1/3,0)、K′=(2/3,2/3,0)，索引201、401。另用最小奇异值平方独立核验Gram最小本征值（逐点评分差<1e−12）。“全BZ”在此指完整24×24离散网格，并非连续BZ的全局优化。',
          '',f'576个候选共有{len(ar["distinct_sets"])}种不同无序AO集合。所选锚点={s["anchor_point"]}；有序AO列（1起）=`{s["columns"]}`；判据={fmt(s["min_eigenvalue"])}；最坏点={s["worst_k"]}；两个K点评分={s["K_eigenvalues"]}。',
          '', '复算选择与现有求解器一致：现有最优锚点流程本来已使用全训练网格最小本征值。选择不使用开发误差。判据对列置换数学上不变，同集合的约1e−16评分差属于舍入效应；保留原算法严格大于的比较及首次出现规则，以复现其有序列与随机初始规范。',
          '', '|候选锚点索引|AO集合（排序）|判据|最坏点|', '|---|---|---:|---|']
        for row in sorted(ar['distinct_sets'],key=lambda r:-r['min_eigenvalue']):
            lines.append(f'|{row["anchor_index"]}|{sorted(row["columns"])}|{fmt(row["min_eigenvalue"])}|{row["worst_k"]}|')
        anchor=[r for r in a['selected'] if r['arm']=='anchor']
        if anchor and 24 in mesh:
            r=anchor[0];b=mesh[24]
            lines+=['',f'按此判据选列后重跑四种子，最小Ω={fmt(r["Omega"])}，开发全目标RMS={fmt(r["target_RMS_meV"])} meV；相对本轮常规24×24的ΔΩ={fmt(r["Omega"]-b["Omega"])}、ΔRMS={fmt(r["target_RMS_meV"]-b["target_RMS_meV"])} meV。']
    pairs=[]
    for seed in SEEDS:
        base=out/'mesh/24'/str(seed);fixed=out/'anchor/24'/str(seed)
        if not all((p/'receipt.json').exists() for p in [base,fixed]):continue
        br,fr=load(base/'receipt.json'),load(fixed/'receipt.json')
        if br['failed'] or fr['failed']:continue
        arrays={}
        for filename,key in [('H_k_wann.h5','H_k_wann'),('U_optimized.h5','U_optimized'),('W_AO.h5','W_AO')]:
            with h5py.File(base/'model'/filename) as f:x=read_complex(f[key])
            with h5py.File(fixed/'model'/filename) as f:y=read_complex(f[key])
            arrays[key]=dict(equal=bool(np.array_equal(x,y)),max_difference=float(np.max(abs(x-y))))
        pairs.append(dict(seed=seed,Omega_delta=fr['Omega']-br['Omega'],arrays=arrays))
    dump(out/'anchor-paired-audit.json',pairs)
    if len(pairs)==4:
        equal=all(v['equal'] for row in pairs for v in row['arrays'].values())
        lines+=['',f'24×24常规与固定重评所选有序列的四种子配对核验：H(k)、U、W_AO数组逐元素完全相同={equal}；详情见anchor-paired-audit.json。']
    if all(n in mesh for n in [18,20,21,22,24]):
        yes=[mesh[n]['target_RMS_meV'] for n in [18,21,24]];no=[mesh[n]['target_RMS_meV'] for n in [20,22]]
        lines+=['','## 假设检验解读','',f'含K的18/21/24最小Ω端点开发全目标RMS依次为 {", ".join(fmt(v) for v in yes)} meV；不含K的20/22依次为 {", ".join(fmt(v) for v in no)} meV。',
           '', '这组对照检验误差退化是否随训练网格精确采到K点反复出现。不同网格的有限差分离散目标与可表示的Fourier范围同时改变；该关联不能单独证明K点是因果根因，也不是显著性p值检验。Ω与开发误差应分别判断。']
        if min(yes)>max(no):lines+=['','本轮所有含K网格的已选端点误差均高于两个不含K网格，支持K点采样与退化相关的假设。']
        else:lines+=['','本轮含K/不含K网格的已选端点误差没有完全分离，不能用“是否含K”单独解释全部结果。']
    lines+=['','## 全部种子','', '|阶段|网格|种子|选中|Ω|开发全目标RMS meV|开发Ef±2 RMS meV|梯度∞|收敛|失败|', '|---|---|---|---|---:|---:|---:|---:|---|---|']
    for r in a['seeds']:
        keys=['arm','mesh','seed','selected','Omega','target_RMS_meV','Ef_pm2_RMS_meV','gradient','converged','failed']
        lines.append('|'+ '|'.join(fmt(r[k]) if k in ['Omega','target_RMS_meV','Ef_pm2_RMS_meV','gradient'] else str(r[k]) for k in keys)+'|')
        if r['failed']:lines+=['',f'失败记录：{r["arm"]}/{r["mesh"]}/{r["seed"]}：{r["error"]}','']
    lines+=['','选中端点已核对完整配置、模型哈希及训练点Fourier重建（误差<1e−9 eV）。完整源快照、输入哈希、作业记录、每种子配置/端点/开发预测保存在本数据目录。', '', '![Mesh comparison](mesh-comparison.png)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    if a['seeds']:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for r in a['seeds']:
            if r['failed']:continue
            color='tab:red' if r['contains_K'] else 'tab:blue';marker='s' if r['arm']=='anchor' else 'o'
            for ax,key in zip(axes,['Omega','target_RMS_meV']):
                ax.scatter(r['mesh']+(.18 if r['arm']=='anchor' else 0),r[key],c=color,marker=marker,alpha=1 if r['selected'] else .3,s=65 if r['selected'] else 28,edgecolors='black' if r['selected'] else 'none')
        axes[0].set_ylabel('Omega');axes[1].set_ylabel('Development target RMS (meV)');axes[1].set_yscale('log')
        for ax in axes:ax.set_xlabel('Training mesh N (N x N)');ax.set_xticks([16,18,20,21,22,24]);ax.grid(alpha=.2)
        fig.suptitle('Red: includes K; blue: excludes K. Black outline: min Omega. Square: anchor rerun.')
        fig.savefig(out/'mesh-comparison.png',dpi=180);fig.savefig(out/'mesh-comparison.pdf');plt.close(fig)
    print('\n'.join(lines[:17]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
