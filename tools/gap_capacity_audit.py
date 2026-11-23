"""Read cached spectra and frozen candidate receipts; no model fitting or rescoring."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

EXTRAS = [0,1,2,4,6,9]
METRICS = ['all_target','Ef_pm2']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, value):
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def csv_write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def eligible(r):
    return not r.get('failed',True) and math.isfinite(r.get('Omega',float('nan')))


def min_gap(e,k,boundary):
    assert e.shape[0]==len(k) and np.isfinite(e).all()
    assert np.min(np.diff(e,axis=1))>=-1e-10
    gaps=e[:,boundary]-e[:,boundary-1];i=int(gaps.argmin())
    return dict(gap_meV=float(1000*gaps[i]),k_index_1based=i+1,k=k[i].tolist(),
                target_top_energy_eV=float(e[i,boundary-1]),first_upper_energy_eV=float(e[i,boundary]))


def separation(rows,metric,sampling):
    data=[(r['material'],r['grouped'][metric]['best']['extra']>0,r['gaps'][sampling]['gap_meV'])
          for r in rows if r['grouped'][metric]['best'] is not None]
    pos=[x for x in data if x[1]];neg=[x for x in data if not x[1]]
    assert pos and neg
    auc=sum(float(p[2]<n[2])+.5*float(p[2]==n[2]) for p in pos for n in neg)/(len(pos)*len(neg))
    values=sorted(set(x[2] for x in data))
    thresholds=[float(np.nextafter(values[0],-np.inf))]+[(a+b)/2 for a,b in zip(values[:-1],values[1:])]+[values[-1]]
    thresholds_rows=[]
    for t in thresholds:
        tp=sum(x[2]<=t for x in pos);tn=sum(x[2]>t for x in neg)
        thresholds_rows.append(dict(threshold_meV=t,TP=tp,TN=tn,FP=len(neg)-tn,FN=len(pos)-tp,
            accuracy=(tp+tn)/len(data),balanced_accuracy=.5*(tp/len(pos)+tn/len(neg)),
            misclassified=[x[0] for x in data if (x[2]<=t)!=x[1]]))
    return dict(n_positive=len(pos),n_zero=len(neg),
        positive_range_meV=[min(x[2] for x in pos),max(x[2] for x in pos)],
        zero_range_meV=[min(x[2] for x in neg),max(x[2] for x in neg)],
        AUC_smaller_gap_predicts_positive=auc,
        perfectly_separable_by_smaller_gap=max(x[2] for x in pos)<min(x[2] for x in neg),
        best_accuracy_threshold=max(thresholds_rows,key=lambda x:(x['accuracy'],-x['threshold_meV'])),
        best_balanced_accuracy_threshold=max(thresholds_rows,key=lambda x:(x['balanced_accuracy'],-x['threshold_meV'])))


def analyze(base,out):
    regpath=base/'registration.json';reg=json.loads(regpath.read_text());rows=[];raw=[]
    for m,meta in reg['materials'].items():
        n=meta['target_count'];b=meta['target_offset']+n
        trainpath=base/'development'/m/'spectra.npz';pathpath=base/'plot-pao-cache'/f'{m}-pao.npz'
        with np.load(trainpath) as z:
            train,tk=z['training_full'],z['training_k']
        with np.load(pathpath) as z:
            path,pk=z['pao_all_eV'],z['k_fractional']
        expected=np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])
        assert np.array_equal(tk,expected)
        nodes=np.array([[0,0,0],[.5,0,0],[1/3,1/3,0],[0,0,0]])
        expected_path=np.concatenate([np.linspace(a,b,161)[:-1] for a,b in zip(nodes[:-1],nodes[1:])]+[nodes[-1:]])
        assert pk.shape==(481,3) and np.array_equal(pk,expected_path)
        choicepath=base/'choices'/f'{m}.json';choice=json.loads(choicepath.read_text());receipts=[]
        for i,c in enumerate(meta['candidates']):
            receiptpath=base/'search'/m/f'{i:02}'/'receipt.json';r=json.loads(receiptpath.read_text())
            assert sha(receiptpath)==choice['search_receipt_sha256'][str(i)]
            assert r['label']==c['id'] and r['seed']==2026111921
            extra=c['config']['num_wann']-n;assert extra in EXTRAS
            row=dict(material=m,index=i,candidate=c['id'],extra=extra,eligible=eligible(r),
                failed=r.get('failed'),converged=r.get('converged'),Omega=r.get('Omega'),
                error=r.get('error'),receipt_sha256=sha(receiptpath))
            for metric in METRICS:
                v=r.get('development',{}).get(metric)
                row[metric+'_RMS_meV']=None if v is None else v['RMS_meV']
            receipts.append(row);raw.append(row)
        grouped={}
        for metric in METRICS:
            field=metric+'_RMS_meV';valid=[r for r in receipts if r['eligible'] and r[field] is not None]
            best=min(valid,key=lambda r:(r[field],r['index'])) if valid else None
            assert (None if best is None else best['index'])==choice['choices'][metric]
            per_extra={}
            for extra in EXTRAS:
                pool=[r for r in valid if r['extra']==extra]
                chosen=min(pool,key=lambda r:(r[field],r['index'])) if pool else None
                per_extra[str(extra)]=None if chosen is None else dict(candidate=chosen['candidate'],
                    RMS_meV=chosen[field],converged=chosen['converged'],
                    delta_best_meV=chosen[field]-best[field],
                    percent_above_best=100*(chosen[field]/best[field]-1))
            grouped[metric]=dict(best=None if best is None else dict(extra=best['extra'],candidate=best['candidate'],RMS_meV=best[field]),by_extra=per_extra)
        rows.append(dict(material=m,target_bands_1based=[meta['target_offset']+1,b],
            gaps=dict(train=min_gap(train,tk,b),path=min_gap(path,pk,b)),grouped=grouped,
            provenance=dict(training_sha256=sha(trainpath),path_sha256=sha(pathpath),choices_sha256=sha(choicepath))))
    sep={metric:{s:separation(rows,metric,s) for s in ['train','path']} for metric in METRICS}
    result=dict(registration_sha256=sha(regpath),materials=rows,separation=sep)
    dump(out/'results.json',result);csv_write(out/'all-candidates.csv',raw)
    summary=[]
    for r in rows:
        v=dict(material=r['material'],train_gap_meV=r['gaps']['train']['gap_meV'],path_gap_meV=r['gaps']['path']['gap_meV'])
        for metric in METRICS:
            g=r['grouped'][metric];v[metric+'_best_extra']=None if g['best'] is None else g['best']['extra']
            for extra in EXTRAS:
                x=g['by_extra'][str(extra)]
                for key in ['RMS_meV','delta_best_meV','percent_above_best','candidate']:
                    v[f'{metric}_extra{extra}_{key}']=None if x is None else x[key]
        summary.append(v)
    csv_write(out/'summary.csv',summary)
    report(result,out)


def report(result,out):
    rows=result['materials'];s=result['separation']['all_target']
    lines=['# 同 k 带间距与 final-validation 容量筛选','',
        '仅只读已有训练谱、能带图 PAO 全谱缓存、候选筛选 receipt 和冻结登记；没有运行 DFT、SCDM、MLWF、模型插值或误差重评，也未读取留出集。输出是新派生表。','',
        '## 口径','',
        '间距 = min_k [E_(o+N+1)(k)−E_(o+N)(k)]，只看最高目标带和其上的第一条非目标带。训练网格为16×16×1的256点；能带图原始高对称路径为 Γ–M–K–Γ、481点，节点索引为1/161/321/481。两套采样彼此不包含，故任一最小值都可能更小；不做连续k最优化。缓存训练能量为绝对值，路径为相对Ef值，能量差不受平移影响。','',
        '每个 extra 的开发误差取原14候选中该容量的最小有效 RMS，包含 new-A（extra0）、B（extra6）和同容量两个μ网格候选。严格沿原协议：failed=false且Ω有限才有效；有限未收敛端点仍参与。这里是单种子2026111921、原600秒筛选阶段，不是四种子确认、最终留出或新运行。两个μ的完整结果和失败原因另见 all-candidates.csv。','',
        '以全目标验证选择的 extra 分组作为主分析；Ef±2 完整结果另列。每个extra=1/2与同材料14候选中的最优相减，报告绝对差及相对差。','',
        '## 最小同 k 间距','',
        '|材料|训练（meV）|路径（meV）|最优extra 全目标/Ef±2|训练最小值k|路径最小值k|',
        '|---|---:|---:|---:|---|---|']
    def best_extra(r,metric):
        x=r['grouped'][metric]['best'];return 'NA' if x is None else str(x['extra'])
    for r in rows:
        t,p=r['gaps']['train'],r['gaps']['path']
        lines.append(f"|{r['material']}|{t['gap_meV']:.6f}|{p['gap_meV']:.6f}|{best_extra(r,'all_target')}/{best_extra(r,'Ef_pm2')}|{t['k']}|{p['k']}|")
    for metric,title in [('all_target','全目标'),('Ef_pm2','Ef±2')]:
        lines+=['',f'## {title}开发 RMS（meV）','',
            '|材料|extra0|extra1|extra2|extra4|extra6|extra9|最优extra|extra1 比最优多|extra2 比最优多|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            g=r['grouped'][metric];cells=[]
            for e in EXTRAS:
                x=g['by_extra'][str(e)];cells.append('NA' if x is None else f"{x['RMS_meV']:.6f}")
            delta=[]
            for e in [1,2]:
                x=g['by_extra'][str(e)];delta.append('NA' if x is None else f"+{x['delta_best_meV']:.6f} ({x['percent_above_best']:.2f}%)")
            lines.append(f"|{r['material']}|"+'|'.join(cells)+f"|{best_extra(r,metric)}|"+'|'.join(delta)+'|')
        lines+=['','NA：该指标无参考目标态，或该容量全部候选失败；不将失败当作零误差，也不补跑。hBN 的 Ef±2 全部无参考态。']
    lines+=['','## 能否分开 extra=0 与 extra>0','',
        '主分组：extra=0有5个材料，extra>0有11个材料；假设“间距越小越可能需要额外容量”。AUC为正组与零组的全部配对中，正组间距较小的比例（同值计半）；只作这16材料的回顾性描述。','',
        '|采样|extra=0间距范围（meV）|extra>0范围（meV）|AUC|单阈值最大样本内正确率|',
        '|---|---:|---:|---:|---:|']
    for sampling,title in [('train','训练'),('path','路径')]:
        q=s[sampling];b=q['best_accuracy_threshold']
        lines.append(f"|{title}|{q['zero_range_meV'][0]:.6f}–{q['zero_range_meV'][1]:.6f}|{q['positive_range_meV'][0]:.6f}–{q['positive_range_meV'][1]:.6f}|{q['AUC_smaller_gap_predicts_positive']:.6f}|{b['accuracy']*16:.0f}/16|")
        lines+=[]
    lines+=['',
        '两组范围重叠，不能完全分开。路径能发现训练粗网格遗漏的小间距，但小间距本身并不充分：SnS2路径最小1.571 meV却选extra0，PtSe2为26.646 meV却选extra6；MoSe2路径仍有481.969 meV间距却选extra6。间距也不唯一决定最优extra的数值。',
        '上表阈值用同16个标签回顾性调优；不是预登记规则、不是独立预测验证。不能把样本内正确率视为泛化表现。完整JSON也给出平衡正确率最佳阈值和混淆计数，并按Ef±2标签另算。','']
    for sampling,title in [('train','训练'),('path','路径')]:
        q=s[sampling];b=q['best_accuracy_threshold'];bal=q['best_balanced_accuracy_threshold']
        lines.append(f"- {title}最大正确率阈值例：间距≤{b['threshold_meV']:.6f} meV判extra>0；TP/TN/FP/FN={b['TP']}/{b['TN']}/{b['FP']}/{b['FN']}；误判：{', '.join(b['misclassified'])}。平衡正确率最优阈值为{bal['threshold_meV']:.6f} meV，平衡正确率{bal['balanced_accuracy']:.6f}。")
    lines+=['','## 数据检查与复现','',
        '逐一校验16个训练网格、481点路径、有限且逐k排序的能谱；全部224份候选回执SHA256与已冻结choices匹配；按原有效性规则重算的两种开发指标最优索引与choices全部一致。','',
        f'完整输出：`{out.resolve()}`，results.json含每个最小间距的k坐标、能量、逐extra最优候选、阈值差和分组统计；summary.csv为宽表；all-candidates.csv保留全部224候选。','',
        '```bash','source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh',
        '"$AW_PYTHON" /home/public/dftcourse3/liwensheng/AutoWannier/tools/gap_capacity_audit.py \\',
        '  --final-dir "$AW_DATA/final-validation-20261123" \\',
        '  --output "$AW_DATA/gap-capacity-replay"','```']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--final-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);analyze(a.final_dir,a.output)
    print(a.output/'REPORT.md')

if __name__=='__main__':main()
