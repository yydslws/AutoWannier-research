"""Read-only live development summary; never creates or reads holdout points."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def f(x):return 'NA' if x is None else f'{x:.6f}'
rows=[]
lines=['# 六材料：开发阶段进度','',
       ('预测均在模型优化前提交；规则判定只用开发集。开发已完成，留出最终评分见 RESULTS.md。' if (BASE/'holdout/results.json').exists() else '预测均在模型优化前提交；规则判定只用开发集。留出点尚未生成，不报告留出评分。'),'',
       '|材料|训练最高带均值|预测|不扫目标RMS|扫描目标RMS|规则正确|状态|',
       '|---|---:|---|---:|---:|---|---|']
for material in ['WS2','PtS2','ZrTe2','NbSe2','InS','GaN']:
    overrides=load(BASE/'dft-result-overrides.json') if (BASE/'dft-result-overrides.json').exists() else {}
    dft=load(Path(overrides.get(material,BASE/'dft'/material/'result.json')))
    predpath=BASE/'predictions'/f'{material}.json'
    if not predpath.exists():
        lines.append(f"|{material}|NA|NA|NA|NA|无法判定|{dft.get('error','训练预测待生成')}|");continue
    prediction=load(predpath);p=prediction['capacity_rule'];done=BASE/'runs'/material/'complete.json'
    if done.exists():
        row=load(done);rows.append(row)
        lines.append(f"|{material}|{f(p['highest_target_band_mean'])}|{p['predicted_policy']}|{f(row['development_no_scan_RMS_meV'])}|{f(row['development_scan_RMS_meV'])}|{row['rule_correct']}|完成|")
    else:
        run=BASE/'runs'/material
        scans=len(list((run/'scan/confirmation').glob('*/*/receipt.json')))
        fixed=len(list((run/'none/confirmation').glob('*/*/receipt.json')))
        lines.append(f"|{material}|{f(p['highest_target_band_mean'])}|{p['predicted_policy']}|NA|NA|待确认|扫描确认{scans}种子，不扫确认{fixed}种子|")
lines+=['','不扫预测正确条件：E_no≤1.5E_scan 或 E_no−E_scan<0.5 meV；要扫预测正确条件：E_no>1.5E_scan。',
        'CLI 使用 `select --capacity-policy auto`；`predict` 命令只计算训练投影度。',
        'NbSe2 初次SCF失败已保留；事先登记的一次严格SCF修复合格。训练预测另行提交后才优化。全部两臂完成并冻结之前不生成留出点。']
(BASE/'DEVELOPMENT.md').write_text('\n'.join(lines)+'\n')
(BASE/'development-progress.json').write_text(json.dumps(dict(completed=rows,holdout_generated=(BASE/'holdout').exists()),indent=2)+'\n')
print('\n'.join(lines))
