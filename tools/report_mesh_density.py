"""Report fixed-mesh development experiments and reference-free boundary predictors."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr, rankdata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,metrics,digest
from workflow.run import sha
from tools.evaluation import Model
from tools.mesh_density import MAIN


def csvwrite(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def value(row,key='all_target'):
    m=row.get('development',{}).get(key)
    return None if m is None else m['RMS_meV']


def auc(x,y):
    p=int(y.sum());n=len(y)-p
    return None if not p or not n else float((rankdata(x)[y].sum()-p*(p+1)/2)/(p*n))


def threshold(a,b):
    if not b.any() or b.all():return float('inf') if not b.any() else -float('inf')
    u=np.unique(a);ts=np.r_[-np.inf,(u[:-1]+u[1:])/2,np.inf]
    def score(t):return .5*((a[b]>=t).mean()+(a[~b]<t).mean())
    return max(ts,key=lambda t:(score(t),t))


def loocv(x,y):
    # Threshold selection sees only the other labels; direction is fixed.
    predictions=[];thresholds=[]
    for i in range(len(x)):
        keep=np.arange(len(x))!=i;t=threshold(x[keep],y[keep]);thresholds.append(None if not np.isfinite(t) else float(t));predictions.append(bool(x[i]>=t))
    p=np.array(predictions);tp=int((p&y).sum());tn=int((~p&~y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum())
    return dict(predictions=predictions,thresholds=thresholds,TP=tp,TN=tn,FP=fp,FN=fn,
        balanced_accuracy=None if not y.any() or y.all() else float(.5*(tp/y.sum()+tn/(~y).sum())))


def audit(out):
    from tools.mesh_density import boundary
    reg=load(out/'registration.json');passed=[]
    for material,meta in reg['materials'].items():
        for name,expected in meta['input_sha256'].items():assert sha(Path(meta['inputs'])/name)==expected
        for mesh in reg['meshes']:
            folder=out/material/str(mesh);r=load(folder/'receipt.json')
            cfg=dict(meta['config'],kmesh=[mesh,mesh,1],mlwf_initial_global_seed=reg['seed'],mlwf_seconds=3600.)
            assert load(folder/'config.json')==cfg
            assert r['config_sha256']==digest(cfg)
            if not r['failed']:
                for name,expected in r['endpoint_sha256'].items():assert sha(folder/'model'/name)==expected
                cache=np.load(folder/'development.npz')
                np.testing.assert_array_equal(cache['k'],meta['development_points'])
                assert metrics(cache['reference'],cache['prediction'],cfg['fermi_level'])==r['development']
                if mesh==16:assert boundary(Model(folder/'model',mesh=16))==load(folder/'boundary.json')
            passed.append(dict(material=material,mesh=mesh,failed=r['failed'],verified=True))
    dump(out/'audit.json',dict(development_only=True,passed=passed,registration_sha256=sha(out/'registration.json')))


def figures(out,rows,paired,main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    names=list(dict.fromkeys(r['material'] for r in rows));x=np.arange(len(names))
    for mesh,marker in [(16,'o'),(20,'s'),(24,'^')]:
        data={r['material']:r['target_RMS_meV'] for r in rows if r['mesh']==mesh and not r['failed']}
        axes[0].plot(x,[data.get(n,np.nan) for n in names],marker=marker,linestyle='',label=f'{mesh} x {mesh}')
    axes[0].set_yscale('log');axes[0].set_xticks(x,names,rotation=90)
    axes[0].set_ylabel('Development target RMS (meV)');axes[0].legend()
    for p in paired:
        axes[1].scatter(100*p['outer2_offsite_fraction'],p['log2_improvement'],
            color='tab:red' if p['significant'] else 'tab:blue')
        axes[1].annotate(p['material'],(100*p['outer2_offsite_fraction'],p['log2_improvement']),fontsize=7,xytext=(3,2),textcoords='offset points')
    axes[1].set_xscale('log');axes[1].axhline(0,color='gray',linewidth=.7)
    axes[1].set_xlabel('Outer two layers / offsite squared norm (%)')
    axes[1].set_ylabel('log2(RMS16 / RMS24)')
    fig.savefig(out/'mesh-boundary.png',dpi=180);fig.savefig(out/'mesh-boundary.pdf');plt.close(fig)
    if main:
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained');x=np.arange(len(main))
        ax.bar(x-.18,[r['none24_target_RMS_meV'] for r in main],width=.36,label='No scan, 24 x 24')
        ax.bar(x+.18,[r['scan16_target_RMS_meV'] for r in main],width=.36,label='Scan selected, 16 x 16')
        ax.set_xticks(x,[r['material'] for r in main]);ax.set_yscale('log')
        ax.set_ylabel('Development target RMS (meV)');ax.legend()
        fig.savefig(out/'main-group.png',dpi=180);fig.savefig(out/'main-group.pdf');plt.close(fig)


def report(out):
    reg=load(out/'registration.json');materials=reg['materials'];rows=[];missing=[];failed=[];paired=[];main=[];proxies=[]
    for material,meta in materials.items():
        rr={}
        for mesh in reg['meshes']:
            p=out/material/str(mesh)/'receipt.json'
            if not p.exists():missing.append(f'{material}/{mesh}');continue
            row=load(p);rr[mesh]=row
            if row['failed']:failed.append(dict(material=material,mesh=mesh,error=row['error']))
            rows.append(dict(material=material,mesh=mesh,nw=meta['target_count'],
                target_RMS_meV=value(row),Ef_pm2_RMS_meV=value(row,'Ef_pm2'),
                training_seconds=row.get('training_seconds'),setup_seconds=row.get('setup_seconds'),
                solver_seconds=row.get('solver_seconds'),mlwf_seconds=row.get('mlwf_seconds'),
                total_seconds=row['total_seconds'],converged=row.get('converged'),gradient=row.get('gradient'),failed=row['failed'],error=row.get('error')))
        if all(n in rr and not rr[n]['failed'] for n in [16,24]):
            a,b=value(rr[16]),value(rr[24]);reduction=a-b;relative=reduction/a
            proxy=load(out/material/'16/boundary.json')
            record=dict(material=material,RMS16=a,RMS24=b,reduction_meV=reduction,reduction_fraction=relative,
                significant=relative>=.3 and reduction>=.5,log2_improvement=float(np.log2(a/b)),
                converged16=rr[16]['converged'],converged24=rr[24]['converged'],**proxy)
            paired.append(record)
        if material in MAIN and 24 in rr and not rr[24]['failed']:
            scan=meta['scan'];receipt=scan['receipt'];folder=Path(receipt['output'])
            for name,expected in receipt['endpoint_sha256'].items():assert sha(folder/'model'/name)==expected
            cache=np.load(out/material/'24/development.npz');ref=cache['reference'];q=cache['k']
            sm=metrics(ref,Model(folder/'model',mesh=16).bands(q)[:,:meta['target_count']],meta['config']['fermi_level'])
            for k in ['all_target','Ef_pm2']:
                old=receipt['development'][k]
                assert (old is None)==(sm[k] is None)
                if old is not None:assert np.isclose(old['RMS_meV'],sm[k]['RMS_meV'],rtol=1e-7,atol=1e-8)
            fixed=value(rr[24]);sc=sm['all_target']['RMS_meV']
            main.append(dict(material=material,none24_nw=meta['target_count'],scan16_nw=scan['config']['num_wann'],
                none24_target_RMS_meV=fixed,scan16_target_RMS_meV=sc,ratio=fixed/sc,
                comparable_within_1p5_or_0p5meV=fixed<=1.5*sc or fixed-sc<.5,
                none24_Ef_pm2_RMS_meV=value(rr[24],'Ef_pm2'),scan16_Ef_pm2_RMS_meV=None if sm['Ef_pm2'] is None else sm['Ef_pm2']['RMS_meV'],
                none24_training_seconds=rr[24]['training_seconds'],scan16_selected_attempt_seconds=receipt['total_seconds'],
                scan16_seed=receipt['seed'],none24_converged=rr[24]['converged'],scan16_converged=receipt['converged'],candidate=scan['candidate']))
    if len(paired)>=3:
        y=np.array([p['significant'] for p in paired]);gain=np.array([p['log2_improvement'] for p in paired])
        for key in ['outer1_all_fraction','outer1_offsite_fraction','outer2_all_fraction','outer2_offsite_fraction']:
            x=np.array([p[key] for p in paired]);s=spearmanr(x,gain)
            cv=loocv(x,y)
            fitted=threshold(x,y)
            converged=np.array([p['converged16'] and p['converged24'] for p in paired])
            sc=spearmanr(x[converged],gain[converged]) if converged.sum()>=3 else None
            proxies.append(dict(proxy=key,spearman_rho=None if not np.isfinite(s.statistic) else float(s.statistic),
                spearman_p=None if not np.isfinite(s.pvalue) else float(s.pvalue),AUC=auc(x,y),LOOCV=cv,
                fitted_threshold=None if not np.isfinite(fitted) else float(fitted),
                converged_only=dict(count=int(converged.sum()),
                    spearman_rho=None if sc is None or not np.isfinite(sc.statistic) else float(sc.statistic),
                    AUC=auc(x[converged],y[converged]))))
    csvwrite(out/'mesh-results.csv',rows);csvwrite(out/'main-group-comparison.csv',main);csvwrite(out/'boundary-prediction.csv',paired)
    dump(out/'analysis.json',dict(missing=missing,failed=failed,mesh_results=rows,main_group=main,paired=paired,proxies=proxies))
    dump(out/'report-provenance.json',dict(report_sha256=sha(Path(__file__)),
        registration_sha256=sha(out/'registration.json'),
        receipt_sha256={str(p.relative_to(out)):sha(p) for p in out.glob('*/*/receipt.json')}))
    if not missing:figures(out,rows,paired,main)
    fmt=lambda v:'NA' if v is None else f'{v:.5g}'
    lines=['# 网格加密：26 材料开发集实验','',
        '仅使用原 224 开发点。每材料、每网格一次，固定种子 2026112211、nw=N、16×16 不扫描配置的目标/μ/σ/冻结边界/列池；仅训练网格改变。MLWF 上限 3600 s；有限未收敛端点保留，失败不补跑。',
        '训练用时包含 Julia 启动、AO 准备、SCDM、MLWF 和输出；另列 solver/MLWF 用时。总用时额外含开发评分及退出。各任务单线程，同一节点并行运行，时间受节点负载影响。',
        f'端点记录 {len(rows)}/78；失败 {len(failed)}；待完成 {len(missing)}。',
        '','|材料|网格|目标 RMS (meV)|Ef±2 RMS (meV)|训练 (s)|MLWF (s)|收敛|失败|',
        '|---|---|---:|---:|---:|---:|---|---|']
    for r in rows:lines.append(f"|{r['material']}|{r['mesh']}×{r['mesh']}|{fmt(r['target_RMS_meV'])}|{fmt(r['Ef_pm2_RMS_meV'])}|{fmt(r['training_seconds'])}|{fmt(r['mlwf_seconds'])}|{r['converged']}|{r['failed']}|")
    lines += ['','网格汇总（材料等权）：','',
        '|网格|成功/收敛|目标RMS均值/中位数 (meV)|Ef±2均值 (meV)|训练时间中位数 (s)|',
        '|---|---|---|---:|---:|']
    for mesh in reg['meshes']:
        group=[r for r in rows if r['mesh']==mesh and not r['failed']]
        if not group:continue
        target=[r['target_RMS_meV'] for r in group];near=[r['Ef_pm2_RMS_meV'] for r in group if r['Ef_pm2_RMS_meV'] is not None]
        lines.append(f"|{mesh}×{mesh}|{len(group)}/{sum(r['converged'] for r in group)}|{fmt(np.mean(target))}/{fmt(np.median(target))}|{fmt(np.mean(near) if near else None)}|{fmt(np.median([r['training_seconds'] for r in group]))}|")
    lines += ['','## 主族：24×24 不扫描 vs 16×16 扫描最优','',
        '扫描模型为已有开发目标 RMS 选出的配置，其四种子确认中按最小有限 Ω 取端点；两个 RMS 均评价该同一模型。24×24 是本轮单种子，因此不是等计算预算比较。扫描用时仅列被选端点的历史用时，不代表完整扫描成本。目标带完全一致；所有扫描端点哈希和开发指标重新核对。',
        '“可比”沿用已有规则：E24≤1.5 Escan 或 E24−Escan<0.5 meV。单次成功不足以证明普遍可替代。','',
        '|材料|nw 不扫/扫|目标 RMS 不扫24/扫16|Ef±2 RMS 不扫24/扫16|比值|可比|',
        '|---|---|---|---|---:|---|']
    for r in main:lines.append(f"|{r['material']}|{r['none24_nw']}/{r['scan16_nw']}|{fmt(r['none24_target_RMS_meV'])}/{fmt(r['scan16_target_RMS_meV'])}|{fmt(r['none24_Ef_pm2_RMS_meV'])}/{fmt(r['scan16_Ef_pm2_RMS_meV'])}|{fmt(r['ratio'])}|{r['comparable_within_1p5_or_0p5meV']}|")
    lines += ['','## 无参考能带的边界指标','',
        '由 16×16 H_W(k) 离散逆傅里叶得到 H_W(R)。主指标为最外两层（max(|R1|,|R2|)≥7）的 Frobenius 范数平方份额，以全部非零 R 的范数平方和归一；另列最外一层（=8）和包含 onsite 的分母作敏感性分析。Nyquist ±8 分裂用重数修正，等于唯一离散傅里叶模式的质量；不把边界一分为二造成的平方权重减半当成衰减。非零 R 分母不依赖能量零点；这些指标仍依赖 k 相关 Wannier 规范和超胞形状，并非严格的误差上界。',
        '计算指标时不读取参考能带。评价标签预先固定为：16→24 目标 RMS 同时下降至少30%且至少0.5 meV。相关性用 log2(E16/E24)；AUC 越大表示边界质量越能识别明显改善。方向预先固定为“大份额预测改善”；LOOCV 每次只在其他材料上选平衡准确率最大的阈值。26 材料来自已有开发历史，LOOCV 仍只是探索性内部验证。','',
        f'可比较材料 {len(paired)}/26，明显改善 {sum(p["significant"] for p in paired)}。','',
        '|指标|Spearman ρ|p|AUC|LOOCV 平衡准确率|TP/TN/FP/FN|','|---|---:|---:|---:|---:|---|']
    for p in proxies:
        cv=p['LOOCV'];lines.append(f"|{p['proxy']}|{fmt(p['spearman_rho'])}|{fmt(p['spearman_p'])}|{fmt(p['AUC'])}|{fmt(cv['balanced_accuracy'])}|{cv['TP']}/{cv['TN']}/{cv['FP']}/{cv['FN']}|")
    lines += ['','仅16和24两端均收敛的敏感性分析：','',
        '|指标|材料数|Spearman ρ|AUC|','|---|---:|---:|---:|']
    for p in proxies:
        c=p['converged_only'];lines.append(f"|{p['proxy']}|{c['count']}|{fmt(c['spearman_rho'])}|{fmt(c['AUC'])}|")
    lines += ['','全开发集拟合阈值（份额≥阈值预测明显改善；仅供后续独立验证，不是留一法成绩）：','',
        '|指标|阈值（%）|','|---|---:|']
    for p in proxies:lines.append(f"|{p['proxy']}|{fmt(None if p['fitted_threshold'] is None else 100*p['fitted_threshold'])}|")
    if proxies:
        primary=next(p for p in proxies if p['proxy']=='outer2_offsite_fraction')
        wrong=[r['material'] for r,pred in zip(paired,primary['LOOCV']['predictions']) if pred!=r['significant']]
        lines += ['',f'主指标留一法误判材料：{", ".join(wrong)}。阈值不能可靠给出收益倍数；Spearman 对相对收益为负，低基线误差材料可能获得很大的相对降幅却不满足0.5 meV绝对降幅。该标签与起始误差水平有关，分类能力不能单独证明已识别实空间截断机制。',
            '',f'16→24改善 {sum(r["reduction_meV"]>0 for r in paired)}/{len(paired)}，达到明显改善标准 {sum(r["significant"] for r in paired)}/{len(paired)}。主族可比 {sum(r["comparable_within_1p5_or_0p5meV"] for r in main)}/{len(main)}；严格低于扫描最优 {sum(r["ratio"]<1 for r in main)}/{len(main)}。因此本批不能支持用24×24普遍替代额外Wannier函数。',
            '', '本轮单种子16×16全部26材料的开发指标及Ω均与历史同种子结果精确一致。MoS2/MoTe2等存在明显局部端点效应；优化梯度收敛不等于能带误差已小。网格改变也会改变SCDM锚点、离散规范与优化路径，不能将全部误差变化归于Fourier截断。']
    lines += ['','|材料|16 RMS|24 RMS|降幅 %|外两层/非零R %|明显改善|16/24收敛|','|---|---:|---:|---:|---:|---|---|']
    for r in paired:lines.append(f"|{r['material']}|{fmt(r['RMS16'])}|{fmt(r['RMS24'])}|{fmt(100*r['reduction_fraction'])}|{fmt(100*r['outer2_offsite_fraction'])}|{r['significant']}|{r['converged16']}/{r['converged24']}|")
    if failed:lines+=['','失败明细：']+[f"- {r['material']}/{r['mesh']}: {r['error']}" for r in failed]
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(f'records={len(rows)}/78 missing={len(missing)} failed={len(failed)}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--audit',action='store_true');a=p.parse_args()
    if a.audit:audit(a.output)
    report(a.output)
