"""Read-only report for MoTe2 training and fixed-column development controls."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,choose_omega,SEEDS,metrics
from workflow.run import sha
from tools.evaluation import read_complex


def report(out):
    reg=load(out/'registration.json');d=reg['diagnostics'];fmt=lambda v:'NA' if v is None else f'{v:.9g}'
    lines=['# MoTe2训练谱、锚点和对齐：开发集诊断','',
        '本分析仅使用训练与开发点，不读取任何留出坐标或留出评分。训练谱直接从已保存H_W(k)取本征值，与同点PAO谱按目标能量序匹配，另验证Fourier插值重建。',
        '','|模型|nw/目标数|目标PAO带（1起）|训练RMS meV|训练最大误差 meV|开发RMS meV|开发Ef±2 RMS meV|锚点|SVD对齐兜底点数|','|---|---|---|---:|---:|---:|---:|---|---:|']
    for name in ['historical16','same_target16','final24']:
        r=d[name];c=r['config'];o,n=c['common_target_offset'],c['common_target_count'];t=r['training']['all_target'];dev=reg['models'][name]['development']
        lines.append(f"|{name}|{c['num_wann']}/{n}|{o+1}–{o+n}|{fmt(t['RMS_meV'])}|{fmt(t['max_meV'])}|{fmt(dev['all_target']['RMS_meV'])}|{fmt(dev['Ef_pm2']['RMS_meV'])}|{r['anchor']}|{r['fallback_count']}|")
    lines+=['','三个训练谱误差均仅为浮点舍入，说明24×24保留了训练点目标本征值。训练点谱一致本身不保证k相关规范平滑或离网格插值准确。',
        '','## 锚点及有序投影列','']
    for name in ['historical16','same_target16','final24']:
        r=d[name];lines.append(f"- {name}：锚点索引 {r['selected']['anchor_index']}，坐标 {r['anchor']}，AO列（1起、有序） `{r['selected']['columns']}`。")
    lines+=['', '同13带16×16与final24的列集合相同，但顺序及锚点不同。历史11带模型目标/nw不同，其11列不能直接用于13个Wannier函数。固定列对照因此使用同13带16×16模型。',
        '', 'AO编号按输入orbital_types.dat/element.dat的原子与径向壳顺序：2为Mo的第二径向s，9为Mo第二径向p壳的第三分量，10–14为Mo第一径向d壳，18–20为第一个Te的第一径向p壳，37–39为第二个Te的第一径向p壳。历史11带列集合不含2、9。分量仅按文件顺序，不另假定实球谐方向。',
        '', '16×16与24×24的网格派生权重参数略有不同：', '']
    for name in ['same_target16','final24']:
        c=d[name]['config'];lines.append(f"- {name}：mu={fmt(c['scdm_mu'])} eV，sigma={fmt(c['scdm_sigma'])} eV。")
    lines+=['', 'Gamma与(0.125,0,0)的候选评分（全网格min eigenvalue of A†A）：', '', '|网格|Gamma评分|(0.125,0,0)评分|后者减前者|', '|---|---:|---:|---:|']
    for name,anchor_index in [('same_target16',33),('final24',73)]:
        sc=load(Path(reg['models'][name]['output'])/'model/disentangle-report.json')['scdm']
        a=next(r for r in sc['candidates'] if r['anchor_index']==1)
        b=next(r for r in sc['candidates'] if r['anchor_index']==anchor_index)
        assert set(a['columns'])==set(b['columns'])
        lines.append(f"|{name}|{a['min_eigenvalue']:.17g}|{b['min_eigenvalue']:.17g}|{b['min_eigenvalue']-a['min_eigenvalue']:.5g}|")
    lines+=['', '这两个候选的AO集合相同，数学上评分对列置换不变；记录中的差异仅约1e-16，为舍入量级。锚点切换不能解释为物理投影子空间得到明显改善。', '', '固定对照保留24×24的权重参数，只替换有序列；不是把16×16的权重参数也一并迁移。',
        '', '|模型|全网格投影min σ|全网格对齐min σ|', '|---|---:|---:|']
    for name in ['same_target16','final24']:
        lines.append(f"|{name}|{fmt(d[name]['smallest_projection'][0]['projection_min_singular'])}|{fmt(d[name]['smallest_alignment'][0]['alignment_min_singular'])}|")
    lines+=[
        '', '## 24×24最小奇异值点','',
        '投影矩阵A=X[:,columns]为加权Löwdin SCDM矩阵；下表从已保存Gram谱取平方根。冻结对齐矩阵为Q†A，两者分别报告；不是MLWF结束后的M_nn。',
        '', '|k索引（1起）|分数坐标|投影min σ|对齐min σ|对齐秩|兜底|','|---|---|---:|---:|---:|---|']
    for r in d['final24']['smallest_projection']:
        lines.append(f"|{r['k_index']}|({fmt(r['k1'])}, {fmt(r['k2'])}, 0)|{fmt(r['projection_min_singular'])}|{fmt(r['alignment_min_singular'])}|{r['alignment_rank']}|{r['fallback']}|")
    lines+=['','按冻结对齐min σ排序的最小10点：','','|k索引|坐标|对齐min σ|投影min σ|兜底|','|---|---|---:|---:|---|']
    for r in d['final24']['smallest_alignment']:
        lines.append(f"|{r['k_index']}|({fmt(r['k1'])}, {fmt(r['k2'])}, 0)|{fmt(r['alignment_min_singular'])}|{fmt(r['projection_min_singular'])}|{r['fallback']}|")
    lines+=['','24×24全部576点的alignment_unitary_completion_used均为False；没有触发秩不足对齐的SVD酉补全。投影矩阵全网格min σ为'+fmt(d['final24']['smallest_projection'][0]['projection_min_singular'])+'；冻结对齐全网格min σ为'+fmt(d['final24']['smallest_alignment'][0]['alignment_min_singular'])+'。小但非零的奇异值只能说明条件数风险，不能等同已触发兜底。',
        '', '![Training-grid conditioning](conditioning.png)',
        '', '## 固定16×16锚点和投影列的24×24四种子对照','',
        '保持final24的mu/sigma、冻结窗口、nw=13、log形式和3600秒MLWF不变，仅增加固定锚点索引73及同13带16×16有序列。锚点仅用于选列；当列显式固定后，锚点坐标本身不再参与构造，故此试验不能单独拆分锚点与列顺序影响。同一数值随机矩阵作用于置换后的基时，对应的物理初始规范不同，本轮没有做置换协变的初猜匹配。正常梯度收敛时提前停止。3600秒是优化器time_limit；表中MLWF总时间还包含末尾梯度核验等开销。']
    lines+=['', '初次运行种子2026112211、2026112213被外围等待时限终止，未保存端点；原失败记录保留在fixed/long。两者在retry/long中以同配置、同种子重试，MLWF仍为3600秒，仅延长外围等待。表中这两个种子采用重试结果。']
    receipts=[]
    for seed in SEEDS:
        p=out/'fixed/long'/str(seed)/'receipt.json'
        retry=out/'retry/long'/str(seed)/'receipt.json'
        if retry.parent.exists():
            if not retry.exists():continue
            p=retry
        if p.exists():receipts.append(load(p))
    selected=choose_omega(receipts);records=[]
    lines+=['',f'已返回 {len(receipts)}/4。','', '|种子|选中|Ω|梯度∞|收敛|开发目标RMS meV|开发Ef±2 RMS meV|MLWF秒|失败|','|---|---|---:|---:|---|---:|---:|---:|---|']
    for i,r in enumerate(receipts):
        if r['failed']:lines.append(f"|{r['seed']}|False|NA|NA|NA|NA|NA|NA|{r.get('error')}|");continue
        cfg=load(Path(r['output'])/'config.json');assert cfg==dict(reg['fixed_config'],mlwf_initial_global_seed=r['seed'])
        for name,expected in r['endpoint_sha256'].items():assert sha(Path(r['output'])/'model'/name)==expected
        ref=np.load(out/'development-reference.npz')['reference'];pred=np.load(Path(r['output'])/'development.npz')['prediction'];assert metrics(ref,pred,cfg['fermi_level'])==r['development']
        sc=load(Path(r['output'])/'model/disentangle-report.json')['scdm'];assert sc['selected']['columns']==reg['fixed_config']['scdm_fixed_columns'];assert sc['anchor_point']==d['same_target16']['anchor']
        training_ref=np.load(out/'final24-training.npz')['reference']
        with h5py.File(Path(r['output'])/'model/H_k_wann.h5') as h5:
            h=read_complex(h5['H_k_wann']).transpose(0,2,1)
        training_pred=np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2)[:,:cfg['common_target_count']]
        training=metrics(training_ref,training_pred,cfg['fermi_level'])
        assert training['all_target']['max_meV']<1e-6
        projection_sigma=np.sqrt(np.maximum(0,np.min(sc['gram_eigenvalues'],axis=1)))
        original_sc=load(Path(reg['models']['final24']['output'])/'model/disentangle-report.json')['scdm']
        original_sigma=np.sqrt(np.maximum(0,np.min(original_sc['gram_eigenvalues'],axis=1)))
        projection_delta=float(np.max(abs(projection_sigma-original_sigma)))
        assert projection_delta<1e-10
        row=dict(seed=r['seed'],selected=i==selected,Omega=r['Omega'],gradient=r['gradient'],converged=r['converged'],stop=r['stop'],target_RMS=r['development']['all_target']['RMS_meV'],Ef_pm2_RMS=r['development']['Ef_pm2']['RMS_meV'],mlwf_seconds=r['mlwf_seconds'],training_RMS=training['all_target']['RMS_meV'],training_max=training['all_target']['max_meV'],projection_min_singular=float(projection_sigma.min()),alignment_min_singular=min(a['gauge_min_singular'] for a in sc['frozen']),projection_sigma_max_delta=projection_delta,alignment_fallback_count=sum(a.get('alignment_unitary_completion_used',False) for a in sc['frozen']))
        records.append(row)
        lines.append(f"|{r['seed']}|{i==selected}|{fmt(r['Omega'])}|{fmt(r['gradient'])}|{r['converged']}|{fmt(row['target_RMS'])}|{fmt(row['Ef_pm2_RMS'])}|{fmt(r['mlwf_seconds'])}|False|")
    if len(receipts)==4:
        lines+=['',f'开发目标RMS<1 meV：{sum(r["target_RMS"]<1 for r in records)}/{len(records)}。']
        if selected is not None:
            best=receipts[selected];original=reg['models']['final24'];lines+=['',f'按最小有限Ω选择种子 {best["seed"]}，开发目标RMS {fmt(best["development"]["all_target"]["RMS_meV"])} meV，原final24为 {fmt(original["development"]["all_target"]["RMS_meV"])} meV。']
            lines[2:2]=[f"训练点目标谱保留到浮点精度，24×24全网格没有秩不足对齐兜底。固定16×16锚点和有序列后，按最小Ω选择的开发目标RMS为 {fmt(best['development']['all_target']['RMS_meV'])} meV（原final24为 {fmt(original['development']['all_target']['RMS_meV'])} meV）。", '']
            if best['development']['all_target']['RMS_meV']<1:
                lines+=['','固定16×16有序列后，本轮最小Ω端点恢复至1 meV以下。因为选列集合未变，结果支持列顺序/相应SVD规范与有限种子优化路径是关键因素；不能归因于改变AO子空间或锚点坐标本身。没有单独做列置换协变随机初猜或Hessian检验，因此这仍是机制线索，不是唯一因果证明。']
            else:lines+=['','本轮固定对照的最小Ω端点仍未恢复至1 meV以下。不能仅由锚点/列顺序解释退化。']
    if records:
        lines+=['', '固定对照各端点的训练目标RMS也均为浮点舍入量级（最大 '+fmt(max(r['training_RMS'] for r in records))+' meV）；逐种子值见fixed-seeds.csv。', '', '固定列集合不变且24×24权重参数不变；核验全网格投影最小奇异值与原final24的最大差异为 '+fmt(max(r['projection_sigma_max_delta'] for r in records))+'，符合列置换不改变奇异值。']
        with (out/'fixed-seeds.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    dump(out/'analysis.json',dict(development_only=True,diagnostics=d,fixed=records,completed=len(receipts)==4))
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('fixed trials',len(receipts),'/4',records,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);report(p.parse_args().output)
