"""Archive reviewable protocol/results after the once-only holdout is complete."""
from pathlib import Path
import json,hashlib,shutil
b=Path(__file__).resolve().parent
r=Path('/home/public/dftcourse3/liwensheng/AutoWannier/experiments/final-validation/prospective-six')
assert (b/'holdout/results.json').exists()
def cp(src,dest=None):
 src=b/src;dest=r/(dest or src.relative_to(b));dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
for n in ['freeze.json','development-progress.json','DEVELOPMENT.md','pre-freeze-audit.json','prediction-commit.json','prediction-commit-first-five.json','NbSe2-prediction-supplement.json','dft-result-overrides.json','NbSe2-SCF-amendment.json','NbSe2-confirmation-request-withdrawn.json','point-registration.json','holdout-comparison.csv','RESULTS.md','holdout/results.json','holdout/points.json','holdout/opened.json','points/development224.json']:
 cp(n)
for name in ['new_materials.py','run_material.py','finalize.py','development_report.py','retry-NbSe2.py','watch_finalize.py','archive_final.py']:cp(name,'scripts/'+name)
for m in ['WS2','PtS2','ZrTe2','NbSe2','InS','GaN']:
 cp(f'configs/{m}.json');cp(f'runs/{m}/complete.json',f'development/{m}.json')
 cp(f'dft/{m}/raw/openmx.dat',f'dft-inputs/{m}-initial.dat')
 cp(f'dft/{m}/raw/C2DB.POSCAR',f'dft-inputs/{m}.POSCAR')
 for arm in ['scan','none']:
  for n in ['result.json','run.json','choices.json','capacity-decision.json','candidates.json']:
   if (b/f'runs/{m}/{arm}/{n}').exists():cp(f'runs/{m}/{arm}/{n}',f'arms/{m}/{arm}/{n}')
  a=json.loads((b/f'runs/{m}/{arm}/result.json').read_text())
  for metric,selected in a['selected'].items():
   if selected['failed']:continue
   p=Path(selected['receipt']['output'])/'config.json'
   dest=r/f'arms/{m}/{arm}/selected-{metric}-config.json';shutil.copy2(p,dest)
cp('retries/NbSe2-criterion-1e10/dft/NbSe2/raw/openmx.dat','dft-inputs/NbSe2-repair.dat')
files=['new_materials.py','run_material.py','finalize.py','development_report.py','watch_finalize.py','archive_final.py','point-registration.json','prediction-commit.json','prediction-registration.json','source-commit.json']
h={n:hashlib.sha256((b/n).read_bytes()).hexdigest() for n in files}
(b/'campaign-code-sha256.json').write_text(json.dumps(h,indent=2)+'\n');cp('campaign-code-sha256.json')
(b/'development_report.py').exists()
readme='''# 六材料投影度规则前瞻验证

协议先于新计算提交（`ec20fca`）；五材料训练预测先提交（`bcf2b8d`），NbSe2 的一次 SCF 收敛修复先登记（`712793a`），其补充训练预测先提交（`b3204f3`），各自均早于对应模型优化。阈值与判据未用开发或留出误差修改。

训练最高目标带均值：WS2 0.715726、PtS2 0.738651、ZrTe2 0.563344、NbSe2 0.665340，均预测不扫；InS 0.211075、GaN 0.147056，均预测扫描。投影为第一径向壳层的 Löwdin 权重，过渡金属 d＋配体 s,p，主族 s+p；16×16×1 网格256点等权平均。NbSe2 初次末次 NormRD=1.7145e−8 不合格，记录不改写；只收紧停止阈值1e−8→1e−10的一次修复达到1.8e−11，通过原 `<1e−8` 验收线。

两臂固定 μ=U−0.1W、σ=0.2W、冻结窗口规则、log MLWF。固定臂 nw=N，无筛选；扫描 extra=0/1/2/4/6/9，各600s开发筛选，按目标与Ef±2分别选配置；每配置四种子各最多3600s，选最小有限Ω。配置完全相同时两臂可共享四种子确认。失败候选保留，不替换、不重跑。规则成败按开发目标RMS判断：预测不扫用 E_no≤1.5E_scan 或 E_no−E_scan<0.5meV；预测扫描用 E_no>1.5E_scan。

全部两臂配置、端点及开发判定冻结后才生成1000个新留出点，独立于256个训练点和224个开发点。主表每臂目标与Ef±2指标来自同一目标RMS所选配置；另列Ef±2选配置路径。留出仅评分，不重新选择。

'''
readme+=(b/'RESULTS.md').read_text().replace('# 六材料投影度规则：前瞻结果','## 前瞻结果',1)+'\n'
readme+='## 有效候选与选定端点\n\n|材料|有效扫描候选/6|扫描所选额外条数|不扫描端点收敛|扫描端点收敛|\n|---|---:|---:|---|---|\n'
for m in ['WS2','PtS2','ZrTe2','NbSe2','InS','GaN']:
 a={arm:json.loads((b/f'runs/{m}/{arm}/result.json').read_text()) for arm in ['scan','none']}
 valid=sum(not x['failed'] for x in a['scan']['screen'])
 sel={arm:a[arm]['selected']['all_target'] for arm in a}
 cfg=json.loads((Path(sel['scan']['receipt']['output'])/'config.json').read_text())
 n=json.loads((b/f'predictions/{m}.json').read_text())['target_count']
 readme+=f"|{m}|{valid}/6|{cfg['num_wann']-n}|{sel['none']['receipt']['converged']}|{sel['scan']['receipt']['converged']}|\n"
readme+='\n扫描最优指有效候选中的开发集最优；失败原因及每个种子的收敛状态、Ω和误差均在 `arms/` 原记录中。\n'

readme+='''## 记录与复现

`freeze.json` 保存冻结时六材料结果、选择及输入/端点哈希；`arms/` 保存配置网格、开发选择、四种子记录和最终配置。`predictions/` 与补充提交记录保存训练先验；`holdout/`、`points/` 和 CSV 保存本轮一次评分。`dft-status/` 同时保留 NbSe2 原失败与修复；`dft-inputs/` 保留结构和原始输入。H/S、全部 MLWF 原始端点在服务器数据根目录：`/home/public/dftcourse3/liwensheng/autowannier-data/projectability-prospective-six-20261124/`。

`scripts/` 以自身目录为数据根，复现时放回上述数据根目录，并使用 `source-commit.json` 指定的源码快照。`campaign-code-sha256.json` 记录归档脚本版本。WS2/PtS2/ZrTe2共享不扫描臂的旧`run.json`策略字段来自扫描臂；`result.json`明确记录共享来源，配置内容和输入/端点哈希均已核验。未改写运行原件。

CLI：`predict --config CONFIG --deeph_dir INPUT --output prediction.json` 只读训练输入；`select ... --capacity-policy auto` 先计算投影度再自动分支，`scan/none` 强制对照臂，默认 `legacy` 保留历史流程。CLI26项、评分3项测试已通过。
'''
(r/'README.md').write_text(readme)
print('Archived final prospective experiment')
