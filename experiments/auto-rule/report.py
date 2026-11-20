"""Tabulate all preregistered outcomes without conclusions or blind access."""
import os,sys,json,hashlib,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
BASE=Path(os.environ['AW_DATA'])/'auto-rule-dev-20261120'
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import dump
reg=json.loads((HERE/'registration.json').read_text());sub=json.loads((BASE/'submission.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(HERE/'SUMMARY.md')==reg['summary_sha256']
assert sha(ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json')==reg['development_sha256']
lines=['# 五材料 A/B × 12/16 开发集结果','','依据[SUMMARY.md](SUMMARY.md)预登记；登记/运行源码提交：`'+sub['code_commit']+'`。60次新运行，三个配对种子2026111921/22/23；全部224个开发点评估，未访问盲测。A为原冻结补足+MLWF配置，B为预登记自动规则。训练网格分别独立生成B参数，A参数不随网格重调。', '', '误差单位meV。三项为全目标、参考Ef±2 eV内、其余目标态RMS；固定谱序比较，无平移/匹配。梯度阈值1e-6，优化预算600 s，外层1800 s；函数实际计时可略超600秒，原样报告。均值为三初始化终点的算术均值；未收敛终点保留，失败不填误差。', '', '总展宽为原midpoint近似的面内离散Omega（Å²），不是精确PAO三维二阶矩。壳层代号Z原子序数-l角动量-r同l径向序号；投影排芯占比=壳层排芯Σ/壳层完整AO谱Σ，严格>0.5移除。完整分母、分子、目标逐带投影及配置见registration.json。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.6e}' if 0<abs(x)<.001 else f'{x:.6f}'
 return str(x).replace('|','/')
def table(title,headers,rows):
 tables[title]=(headers,rows);lines.extend(['',title,'','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',*['| '+' | '.join(fmt(v) for v in r)+' |' for r in rows]])
configrows=[];projectionrows=[];errorrows=[];convergence=[];bandrows=[];aggregate=[];receipts={};frozenrows=[];checks={};failed=[]
for m,r in reg['materials'].items():
 for f,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/f)==h
 for mesh,g in r['grids'].items():
  for sh in g['shell_projection']:projectionrows.append([m,int(mesh),sh['shell'],sh['excluded_sum'],sh['all_sum'],sh['excluded_fraction'],'是' if sh['removed'] else '否'])
  for arm in ['A','B']:
   cfg=g[arm];lower,upper=cfg['scdm_frozen_bounds'];ef=cfg['fermi_level'];removed=', '.join(g['removed_shells']) if arm=='B' else '无（沿用原池）'
   configrows.append([m,int(mesh),arm,cfg['num_wann'],cfg['common_target_count'],cfg['scdm_exclude_bands'],cfg['scdm_mu'],cfg['scdm_sigma'],lower,upper,ef+lower,ef+upper,removed])
   valid=[];convcount=0
   for seed in reg['seeds']:
    key=f'{m}/{mesh}/{arm}/{seed}';out=BASE/'runs'/m/mesh/arm/str(seed);p=out/'receipt.json'
    if not p.exists():raise RuntimeError('Pending '+key)
    receipt=json.loads(p.read_text());receipts[key]=receipt;actual=json.loads((out/'config.json').read_text());assert actual==dict(cfg,mlwf_initial_global_seed=seed)
    assert receipt['MLWF_budget']==600 and receipt['process_timeout']==1800
    if receipt['failed']:
     log=(out/'solve.log').read_text(errors='replace');match=re.search(r'ERROR: (?:LoadError: )?([^\n]+)',log);reason=receipt.get('error') or (match.group(1) if match else receipt.get('failure_excerpt','failed'));failed.append(dict(run=key,reason=reason));errorrows.append([m,int(mesh),arm,seed,None,None,None,'失败']);convergence.append([m,int(mesh),arm,seed,'失败',None,None,None,None,receipt['process_seconds'],None]);bandrows.append([m,int(mesh),arm,seed]+[None]*cfg['common_target_count']);frozenrows.append([m,int(mesh),arm,seed,None,None,upper,ef+upper,removed]);continue
    report=json.loads((out/'disentangle-report.json').read_text())
    for field in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:assert np.isfinite(report[field]) and 0<=report[field]<1e-8
    assert receipt['converged']==(receipt['gradient']<=1e-6)
    assert np.isfinite(receipt['Omega'])
    counts=[v['frozen_count'] for v in report['scdm']['frozen']]
    assert max(counts)<=cfg['num_wann']
    if arm=='B':assert counts==g['B_frozen_counts_each_k']
    assert receipt['training_roundtrip_error_eV']<1e-9
    values=[receipt['metrics'][k]['RMS_meV'] if receipt['metrics'][k] else None for k in ['all_target','Ef_pm2','outside_Ef_pm2']]
    valid.append(values+[receipt['Omega']]);convcount+=int(receipt['converged']);errorrows.append([m,int(mesh),arm,seed,*values,'完成']);convergence.append([m,int(mesh),arm,seed,'是' if receipt['converged'] else '否',receipt['gradient'],receipt['MLWF_seconds'],receipt['iterations'],receipt['stop'],receipt['process_seconds'],receipt['Omega']]);bandrows.append([m,int(mesh),arm,seed]+receipt['metrics']['per_band_RMS_meV']);frozenrows.append([m,int(mesh),arm,seed,min(counts),max(counts),upper,ef+upper,removed]);checks[key]=dict(roundtrip_error_eV=receipt['training_roundtrip_error_eV'],endpoint_errors={f:report[f] for f in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']})
   means=[float(np.mean([v[i] for v in valid])) if valid and all(v[i] is not None for v in valid) else None for i in range(4)]
   aggregate.append([m,int(mesh),arm,len(valid),convcount,*means])
table('配置与最终冻结上限',['材料','网格','组','nw','目标数','排芯数','μ eV','σ eV','冻结下限-Ef eV','最终上限-Ef eV','冻结绝对下限eV','冻结绝对上限eV','移除壳层'],configrows)
table('三种子算术均值',['材料','网格','组','有效终点数','收敛数','全目标RMS meV','Ef±2 RMS meV','其余RMS meV','总展宽Å²'],aggregate)
table('逐初始化三项误差',['材料','网格','组','种子','全目标RMS meV','Ef±2 RMS meV','其余RMS meV','状态'],errorrows)
table('收敛与总展宽',['材料','网格','组','种子','梯度收敛','梯度∞范数','MLWF秒数','迭代数','停止原因','进程秒数','总展宽Å²'],convergence)
table('冻结计数与移除壳层',['材料','网格','组','种子','冻结数min','冻结数max','最终上限-Ef eV','最终绝对上限eV','移除壳层'],frozenrows)
for m in reg['materials']:
 n=reg['materials'][m]['grids']['12']['A']['common_target_count'];o=reg['materials'][m]['grids']['12']['A']['common_target_offset']
 for start in range(0,n,8):table(m+f'逐带{start+1}-{min(start+8,n)}',['材料','网格','组','种子']+[f'T{j+1}/原AO{o+j+1} RMS' for j in range(start,min(start+8,n))],[r[:4]+r[4+start:4+min(start+8,n)] for r in bandrows if r[0]==m])
table('投影排芯占比',['材料','训练网格','壳层','排芯Σ','完整谱Σ','排芯占比','B移除'],projectionrows)
if failed:table('失败记录',['运行','原因'],[[f['run'],f['reason'].replace('\n',' / ')] for f in failed])
(HERE/'TABLES.md').write_text('\n'.join(lines)+'\n')
dump(HERE/'results.json',dict(code_commit=sub['code_commit'],development_only=True,aggregate=aggregate,metrics=errorrows,per_band=bandrows,convergence=convergence,receipts=receipts,failed=failed))
dump(HERE/'verification.json',dict(preregistration_commit=sub['code_commit'],summary_sha256=reg['summary_sha256'],development_sha256=reg['development_sha256'],configured_runs=60,completed_receipts=len(receipts),successful_endpoints=len(checks),failures=len(failed),checks=checks))
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
wb=Workbook();wb.remove(wb.active)
for title,(heads,rows) in tables.items():
 ws=wb.create_sheet(title[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='E2';ws.auto_filter.ref=ws.dimensions
 for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='245B78')
 for j in range(1,len(heads)+1):ws.column_dimensions[get_column_letter(j)].width=23
 for row in ws.iter_rows(min_row=2):
  for c in row:
   if isinstance(c.value,float):c.number_format='0.000000E+00' if 0<abs(c.value)<.001 else '0.000000'
wb.save(HERE/'开发集对照表.xlsx');assert len(receipts)==60 and len(aggregate)==20
print(json.dumps(aggregate,ensure_ascii=False,indent=2));print('Verified',len(receipts),'receipts;',len(checks),'endpoints;',len(failed),'failures')
