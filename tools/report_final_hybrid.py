"""Read only once-scored holdout caches; never refit or interpolate."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,metrics
from workflow.run import sha

def report(out):
 reg=load(out/'registration.json');fr=load(out/'freeze.json');data=load(out/'holdout/results.json');assert data['once_only'] and data['freeze_sha256']==sha(out/'freeze.json') and data['points_sha256']==sha(out/'holdout/points.json')
 for p,h in fr['files'].items():assert sha(p)==h
 rows=[]
 for m,v in reg['materials'].items():
  r=data['materials'][m];cache=np.load(out/'holdout'/f'{m}.npz');ef=v['config']['fermi_level'];lo,n=r['common_offset'],r['common_count'];assert n>0
  row=dict(material=m,common_offset=lo,common_count=n,new_total_seconds=fr['materials'][m]['new_total_seconds'],baseline_total_seconds=fr['materials'][m]['baseline_total_seconds'],new_mlwf_seconds=fr['materials'][m]['new_mlwf_seconds'],baseline_mlwf_seconds=fr['materials'][m]['baseline_mlwf_seconds'],scoring_seconds=r['scoring_seconds'])
  for name in ['baseline','development','omega']:
   item=r[name];o,bn=item['offset'],item['count'];pred=cache[name];ref=cache['reference']
   assert metrics(ref[:,o:o+bn],pred[:,:bn],ef)==item['full']
   assert metrics(ref[:,lo:lo+n],pred[:,lo-o:lo-o+n],ef)==item['common']
   for domain in ['full','common']:
    for metric in ['all_target','Ef_pm2']:
     val=item[domain][metric];row[f'{name}_{domain}_{metric}_RMS_meV']=None if val is None else val['RMS_meV']
   row[name+'_converged']=item['converged'];row[name+'_Omega']=item['Omega'];row[name+'_output']=item['output'];row[name+'_nw']=item['nw']
  rows.append(row)
 with (out/'comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summaries={}
 for method in ['development','omega']:
  sm={}
  for metric in ['all_target','Ef_pm2']:
   pairs=[(r[f'baseline_common_{metric}_RMS_meV'],r[f'{method}_common_{metric}_RMS_meV']) for r in rows if r[f'baseline_common_{metric}_RMS_meV'] is not None and r[f'{method}_common_{metric}_RMS_meV'] is not None];b,a=np.array(pairs).T
   sm[metric]=dict(count=len(pairs),improved=int(sum(a<b)),worse=int(sum(a>b)),baseline_mean=float(b.mean()),new_mean=float(a.mean()),baseline_median=float(np.median(b)),new_median=float(np.median(a)),new_below_1meV=int(sum(a<1)),baseline_below_1meV=int(sum(b<1)))
  sm['converged']=sum(r[method+'_converged'] for r in rows);summaries[method]=sm
 summaries['time']=dict(new_total_seconds=sum(r['new_total_seconds'] for r in rows),baseline_total_seconds=sum(r['baseline_total_seconds'] for r in rows),scoring_seconds=sum(r['scoring_seconds'] for r in rows));summaries['time']['ratio']=summaries['time']['new_total_seconds']/summaries['time']['baseline_total_seconds']
 dump(out/'summary.json',summaries);dump(out/'cache-audit.json',dict(materials=26,cache_metrics_exact=True,frozen_hashes_verified=True,once_only=True,freeze_sha256=sha(out/'freeze.json'),points_sha256=sha(out/'holdout/points.json'),files={str(p.relative_to(out)):sha(p) for p in (out/'holdout').glob('*.npz')}))
 fmt=lambda x:'NA' if x is None else f'{x:.7g}'
 lines=['# 定型混合候选方法：26材料新留出检验','', '规则先登记，开发选择与输入/配置/端点哈希全部冻结后，首次生成共享1000个新二维均匀留出点，一次评分；原子轨道参考每材料一次，每个不同端点插值一次。主路径按开发全目标误差选择四随机24端点+单逐级端点；最小Ω为同池对照。BP只有四随机端点。InSe粗源严格取最小有限Ω，补跑一次细端点；不要求粗源收敛。留出结果未用于改变任何选择。',
 '', '基线为冻结的16×16扫描全目标开发选择端点。主方法、Ω对照均在同一端点上报全目标和Ef±2，不另选近费米路径。不同目标时在共同PAO带区间作主配对，完整新旧目标误差另存comparison.csv。',
 '', '|材料|16扫描目标RMS|开发选择目标RMS|最小Ω目标RMS|16扫描Ef±2 RMS|开发选择Ef±2 RMS|最小Ω Ef±2 RMS|旧总秒|新总秒|', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  keys=['baseline_common_all_target_RMS_meV','development_common_all_target_RMS_meV','omega_common_all_target_RMS_meV','baseline_common_Ef_pm2_RMS_meV','development_common_Ef_pm2_RMS_meV','omega_common_Ef_pm2_RMS_meV','baseline_total_seconds','new_total_seconds']
  lines.append('|'+r['material']+'|'+'|'.join(fmt(r[k]) for k in keys)+'|')
 lines+=['','上述误差单位meV，按共同目标比较；Ef±2无目标态记NA。新方法与Ω对照共用候选与训练成本，不重复计时。总时间为筛选+四随机24+四粗16+逐级24全部必要尝试elapsed秒之和，包含失败、共享去重；基线包含其历史筛选和独立确认，排除控制臂。复用端点按原训练成本计入，不只计本轮评分或增量执行成本；跨历史节点负载不作为严格同机速度比。', '', '## 配对统计','']
 for name,label in [('development','开发全目标误差选择'),('omega','最小Ω选择')]:
  s=summaries[name];lines += [f'### {label}','']
  for metric,label2 in [('all_target','目标RMS'),('Ef_pm2','Ef±2 RMS')]:
   z=s[metric];lines += [f'{label2}：{z["improved"]}/{z["count"]}改善；均值 {fmt(z["baseline_mean"])}→{fmt(z["new_mean"])} meV，中位数 {fmt(z["baseline_median"])}→{fmt(z["new_median"])} meV；低于1 meV {z["baseline_below_1meV"]}→{z["new_below_1meV"]}。','']
  lines += [f'选中端点收敛 {s["converged"]}/26。','']
 t=summaries['time'];lines += [f'累计训练elapsed秒：旧 {fmt(t["baseline_total_seconds"])}，新 {fmt(t["new_total_seconds"])}，比 {fmt(t["ratio"])}；本轮评分 {fmt(t["scoring_seconds"])}秒。','', '所有完整目标/共同目标指标、收敛状态、模型出处和成本见comparison.csv；开发候选见development-candidates.csv，分阶段elapsed与可得历史准备/墙钟见timing-breakdown.csv。旧InSe逐级尝试列为研发成本，不计定型方法；新方法复用的共享阶段没有统一实测总墙钟，不能把跨轮次墙钟直接相加。留出NPZ、opened标记、冻结清单及缓存精确复算审计保存在数据目录。']
 (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(summaries,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);report(p.parse_args().output)
