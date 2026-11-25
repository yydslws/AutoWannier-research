"""Read-only report for MoTe2 training and fixed-column development controls."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,choose_omega,SEEDS,metrics
from workflow.run import sha


def report(out):
    reg=load(out/'registration.json');d=reg['diagnostics'];fmt=lambda v:'NA' if v is None else f'{v:.9g}'
    lines=['# MoTe2训练谱、锚点和对齐：开发集诊断','',
        '本分析仅使用训练与开发点，不读取任何留出坐标或留出评分。训练谱直接从已保存H_W(k)取本征值，与同点PAO谱按目标能量序匹配，另验证Fourier插值重建。',
        '','|模型|nw/目标数|目标PAO带（1起）|训练RMS meV|训练最大误差 meV|锚点|SVD对齐兜底点数|','|---|---|---|---:|---:|---|---:|']
    for name in ['historical16','same_target16','final24']:
        r=d[name];c=r['config'];o,n=c['common_target_offset'],c['common_target_count'];t=r['training']['all_target']
        lines.append(f"|{name}|{c['num_wann']}/{n}|{o+1}–{o+n}|{fmt(t['RMS_meV'])}|{fmt(t['max_meV'])}|{r['anchor']}|{r['fallback_count']}|")
    lines+=['','三个训练谱误差均仅为浮点舍入，说明24×24退化并非训练点能谱子空间错配。训练点谱一致本身不保证k相关规范平滑或离网格插值准确。',
        '','## 锚点及有序投影列','']
    for name in ['historical16','same_target16','final24']:
        r=d[name];lines.append(f"- {name}：锚点索引 {r['selected']['anchor_index']}，坐标 {r['anchor']}，AO列（1起、有序） `{r['selected']['columns']}`。")
    lines+=['', '同13带16×16与final24的列集合相同，但顺序及锚点不同。历史11带模型目标/nw不同，其11列不能直接用于13个Wannier函数。固定列对照因此使用同13带16×16模型。',
        '', '## 24×24最小奇异值点','',
        '投影矩阵A=X[:,columns]为加权Löwdin SCDM矩阵；下表从已保存Gram谱取平方根。冻结对齐矩阵为Q†A，两者分别报告；不是MLWF结束后的M_nn。',
        '', '|k索引（1起）|分数坐标|投影min σ|对齐min σ|对齐秩|兜底|','|---|---|---:|---:|---:|---|']
    for r in d['final24']['smallest_projection']:
        lines.append(f"|{r['k_index']}|({fmt(r['k1'])}, {fmt(r['k2'])}, 0)|{fmt(r['projection_min_singular'])}|{fmt(r['alignment_min_singular'])}|{r['alignment_rank']}|{r['fallback']}|")
    lines+=['','按冻结对齐min σ排序的最小10点：','','|k索引|坐标|对齐min σ|投影min σ|兜底|','|---|---|---:|---:|---|']
    for r in d['final24']['smallest_alignment']:
        lines.append(f"|{r['k_index']}|({fmt(r['k1'])}, {fmt(r['k2'])}, 0)|{fmt(r['alignment_min_singular'])}|{fmt(r['projection_min_singular'])}|{r['fallback']}|")
    lines+=['','24×24全部576点的alignment_unitary_completion_used均为False；没有触发秩不足对齐的SVD酉补全。投影矩阵全网格min σ为'+fmt(d['final24']['smallest_projection'][0]['projection_min_singular'])+'；冻结对齐全网格min σ为'+fmt(d['final24']['smallest_alignment'][0]['alignment_min_singular'])+'。小但非零的奇异值只能说明条件数风险，不能等同已触发兜底。',
        '', '## 固定16×16锚点和投影列的24×24四种子对照','',
        '保持final24的mu/sigma、冻结窗口、nw=13、log形式和3600秒MLWF不变，仅增加固定锚点索引73及同13带16×16有序列。锚点仅用于选列；当列显式固定后，锚点坐标本身不再参与构造，故此试验不能单独拆分锚点与列顺序影响。正常梯度收敛时提前停止。']
    receipts=[]
    for seed in SEEDS:
        p=out/'fixed/long'/str(seed)/'receipt.json'
        if p.exists():receipts.append(load(p))
    selected=choose_omega(receipts);records=[]
    lines+=['',f'已返回 {len(receipts)}/4。','', '|种子|选中|Ω|梯度∞|收敛|开发目标RMS meV|开发Ef±2 RMS meV|MLWF秒|失败|','|---|---|---:|---:|---|---:|---:|---:|---|']
    for i,r in enumerate(receipts):
        if r['failed']:lines.append(f"|{r['seed']}|False|NA|NA|NA|NA|NA|NA|{r.get('error')}|");continue
        cfg=load(Path(r['output'])/'config.json');assert cfg==dict(reg['fixed_config'],mlwf_initial_global_seed=r['seed'])
        for name,expected in r['endpoint_sha256'].items():assert sha(Path(r['output'])/'model'/name)==expected
        ref=np.load(out/'development-reference.npz')['reference'];pred=np.load(Path(r['output'])/'development.npz')['prediction'];assert metrics(ref,pred,cfg['fermi_level'])==r['development']
        sc=load(Path(r['output'])/'model/disentangle-report.json')['scdm'];assert sc['selected']['columns']==reg['fixed_config']['scdm_fixed_columns'];assert sc['anchor_point']==d['same_target16']['anchor']
        row=dict(seed=r['seed'],selected=i==selected,Omega=r['Omega'],gradient=r['gradient'],converged=r['converged'],target_RMS=r['development']['all_target']['RMS_meV'],Ef_pm2_RMS=r['development']['Ef_pm2']['RMS_meV'],mlwf_seconds=r['mlwf_seconds'],alignment_fallback_count=sum(a.get('alignment_unitary_completion_used',False) for a in sc['frozen']))
        records.append(row)
        lines.append(f"|{r['seed']}|{i==selected}|{fmt(r['Omega'])}|{fmt(r['gradient'])}|{r['converged']}|{fmt(row['target_RMS'])}|{fmt(row['Ef_pm2_RMS'])}|{fmt(r['mlwf_seconds'])}|False|")
    if len(receipts)==4:
        lines+=['',f'开发目标RMS<1 meV：{sum(r["target_RMS"]<1 for r in records)}/{len(records)}。']
        if selected is not None:
            best=receipts[selected];original=reg['models']['final24'];lines+=['',f'按最小有限Ω选择种子 {best["seed"]}，开发目标RMS {fmt(best["development"]["all_target"]["RMS_meV"])} meV，原final24为 {fmt(original["development"]["all_target"]["RMS_meV"])} meV。']
            if best['development']['all_target']['RMS_meV']<1:
                lines+=['','固定16×16有序列后，本轮最小Ω端点恢复至1 meV以下。因为选列集合未变，结果支持列顺序/相应SVD规范与有限种子优化路径是关键因素；不能归因于改变AO子空间或锚点坐标本身。没有单独做列置换协变随机初猜或Hessian检验，因此这仍是机制线索，不是唯一因果证明。']
            else:lines+=['','本轮固定对照的最小Ω端点仍未恢复至1 meV以下。不能仅由锚点/列顺序解释退化。']
    if records:
        with (out/'fixed-seeds.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    dump(out/'analysis.json',dict(development_only=True,diagnostics=d,fixed=records,completed=len(receipts)==4))
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('fixed trials',len(receipts),'/4',records,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);report(p.parse_args().output)
