"""Generate reports only from saved metrics; never load holdout coordinates/models."""
from common import *
import gzip
from openpyxl import Workbook

def fmt(x):return 'NA' if x is None else (f'{x:.7g}' if isinstance(x,float) else str(x))
def controls_mean(rr,metric):
 good=[r for r in rr if not r['failed'] and r['test'][metric] is not None]
 return float(np.mean([r['test'][metric]['RMS_meV'] for r in good])) if len(good)==3 else None

def main():
 done=load(BASE/'scoring/complete.json');assert done['success'] and done['results_sha256']==sha(BASE/'scoring/results.json')
 result=load(BASE/'scoring/results.json');reg=load(BASE/'registration.json');summaries=[];endpointrows=[];searchrows=[]
 lines=['# 最终检验：16 材料','', '14 候选的开发集筛选用 native 600 s；最终确认及两组对照均为 native 3600 s。新 1000 留出点在全部模型/选择冻结后一次性打开并评分；未使用此前测试点。旧 12 材料与新 4 材料分别汇总。所有误差单位 meV。','',
 '主路径按开发集全目标 RMS 选配置，第二路径按开发集 Ef±2 RMS 选配置；各自四种子中按 Ω_log 最小选最终端点。对照按三个种子 RMS 算术平均，不按误差挑种子。两路径完全相同配置可共享四种子确认。有限未收敛端点保留。','',
 '|材料|组|方法|候选/种子|全目标 RMS|Ef±2 RMS|其余 RMS|收敛|失败|','|---|---|---|---|---:|---:|---:|---|---|']
 for m in MATERIALS:
  r=result['materials'][m];meta=reg['materials'][m];group='新增4' if m in NEW else '原12'
  if not r['eligible']:
   lines.append('|'+ '|'.join([m,group,'输入/科学条件失败',r['failure'],'NA','NA','NA','NA','是'])+'|');summaries.append(dict(material=m,group=group,method='input_failure',failure=r['failure']));continue
  for method,selection in r['selected'].items():
   e=selection.get('endpoint');v=[None]*3 if e is None else [None if e['test'][k] is None else e['test'][k]['RMS_meV'] for k in ['all_target','Ef_pm2','outside_Ef_pm2']]
   confirm=r['confirmations'].get(selection.get('confirmation_key'),[]);conv=None if e is None else e['converged']
   row=dict(material=m,group=group,method=method,candidate=selection.get('candidate_id'),seed=selection.get('selected_seed'),all_RMS=v[0],near_RMS=v[1],outside_RMS=v[2],selected_converged=conv,confirmation_converged=sum(x.get('converged',False) for x in confirm),confirmation_failed=sum(x['failed'] for x in confirm),failed=selection['failed'])
   summaries.append(row);lines.append('|'+ '|'.join(fmt(x) for x in [m,group,'最终主指标' if method=='all_target' else '最终Ef±2指标',str(selection.get('candidate_id'))+'/'+str(selection.get('selected_seed')),*v,conv,selection['failed']])+'|')
  for method,rr in r['controls'].items():
   v=[controls_mean(rr,k) for k in ['all_target','Ef_pm2','outside_Ef_pm2']];row=dict(material=m,group=group,method=method,all_RMS=v[0],near_RMS=v[1],outside_RMS=v[2],converged=sum(x.get('converged',False) for x in rr),failed=sum(x['failed'] for x in rr));summaries.append(row)
   lines.append('|'+ '|'.join(fmt(x) for x in [m,group,method,'三种子均值',*v,str(row['converged'])+'/3',row['failed']])+'|')
  for kind,groups in [('confirm',r['confirmations']),('control',r['controls'])]:
   for key,rr in groups.items():
    for e in rr:
     er=dict(material=m,kind=kind,key=key,**{k:v for k,v in e.items() if k not in ['test','development']})
     if not e['failed']:
      for dataset in ['test','development']:
       for metric in ['all_target','Ef_pm2','outside_Ef_pm2']:
        z=e[dataset][metric];er[dataset+'_'+metric+'_RMS']=None if z is None else z['RMS_meV'];er[dataset+'_'+metric+'_max']=None if z is None else z['max_meV']
     endpointrows.append(er)
  complete=load(BASE/'complete'/f'{m}.json')
  for i,x in enumerate(complete['search']):
   c=meta['candidates'][i];cfg=c['config'];s=dict(material=m,index=i,candidate=c['id'],nw=cfg['num_wann'],mu=cfg['scdm_mu'],sigma=cfg['scdm_sigma'],frozen_bounds=cfg['scdm_frozen_bounds'],pool=cfg['scdm_column_pool'],failed=x['failed'],error=x.get('error'),converged=x['converged'])
   if not x['failed']:s.update(Omega=x['Omega'],dev_all_RMS=x['development']['all_target']['RMS_meV'],dev_near_RMS=None if x['development']['Ef_pm2'] is None else x['development']['Ef_pm2']['RMS_meV'])
   searchrows.append(s)
 comparisons=[]
 for m in MATERIALS:
  base=next((x for x in summaries if x['material']==m and x['method']=='start-A-standard'),None)
  for metric in ['all_target','Ef_pm2']:
   final=next((x for x in summaries if x['material']==m and x['method']==metric),None)
   for error in ['all_RMS','near_RMS','outside_RMS']:
    a=None if base is None else base[error];b=None if final is None else final[error]
    comparisons.append(dict(material=m,group='new4' if m in NEW else 'old12',path=metric,error=error,start=a,final=b,reduction=None if a is None or b is None else a-b,percent_reduction=None if a is None or b is None or a==0 else 100*(a-b)/a))
 aggregate=[]
 for group,mats in [('old12',OLD),('new4',NEW),('all16',MATERIALS)]:
  for path in ['all_target','Ef_pm2']:
   for error in ['all_RMS','near_RMS','outside_RMS']:
    rr=[r for r in comparisons if r['material'] in mats and r['path']==path and r['error']==error and r['reduction'] is not None]
    aggregate.append(dict(group=group,path=path,error=error,materials=len(mats),comparable=len(rr),unavailable=len(mats)-len(rr),improved=sum(r['reduction']>0 for r in rr),tied=sum(r['reduction']==0 for r in rr),worse=sum(r['reduction']<0 for r in rr),mean_start=float(np.mean([r['start'] for r in rr])) if rr else None,mean_final=float(np.mean([r['final'] for r in rr])) if rr else None,median_start=float(np.median([r['start'] for r in rr])) if rr else None,median_final=float(np.median([r['final'] for r in rr])) if rr else None,mean_reduction=float(np.mean([r['reduction'] for r in rr])) if rr else None,median_reduction=float(np.median([r['reduction'] for r in rr])) if rr else None,mean_percent_reduction=float(np.mean([r['percent_reduction'] for r in rr if r['percent_reduction'] is not None])) if rr else None))
 lines+=['','## 起点 → 最终方法','', '正降幅表示误差降低。主路径、第二指标路径分别列；对照不完整则不可比较，不用有效子集均值顶替三种子均值。','', '|材料|路径|起点全目标 RMS|最终全目标 RMS|绝对降幅|百分比降幅|','|---|---|---:|---:|---:|---:|']
 for r in comparisons:
  if r['error']=='all_RMS':lines.append('|'+ '|'.join(fmt(r[k]) for k in ['material','path','start','final','reduction','percent_reduction'])+'|')
 lines+=['','## 分组汇总','', '|组|路径|误差项|可比/材料|改善/持平/变差|起点均值|最终均值|平均降幅|平均百分比降幅|','|---|---|---|---|---|---:|---:|---:|---:|']
 for r in aggregate:lines.append('|'+ '|'.join(fmt(v) for v in [r['group'],r['path'],r['error'],str(r['comparable'])+'/'+str(r['materials']),str(r['improved'])+'/'+str(r['tied'])+'/'+str(r['worse']),r['mean_start'],r['mean_final'],r['mean_reduction'],r['mean_percent_reduction']])+'|')
 lines+=['','## 选择与逐种子证据','', 'summary.json / results.xlsx 保存全部汇总、逐材料候选与四种子选择、逐端点的开发/新留出三项误差和 max、收敛/残差/停止/耗时。receipts.json.gz 保存完整开发轨迹、配置、冻结/正交/子空间约束、输入与输出哈希及失败。test-results.json 保存所有已冻结确认端点和对照的逐带误差；不据此更改任何选择。','',
 '## 解释边界','', '新留出只用于本次已冻结的整套方案。旧12材料已有开发历史，新增4材料单独报告。结果反映整个选择流程相对起点的变化，不能单独归因于某个优化目标、窗口、网格或种子规则。不同配置 nw 不同，不将未归一化 Ω 跨配置直接混排；Ω 仅用于同配置四种子选择。600 s 筛选误差只用于选配置，最终报告的性能全部来自 3600 s 预算的运行。']
 dump(BASE/'summary.json',dict(materials=summaries,comparisons=comparisons,aggregate=aggregate,search=searchrows,endpoints=endpointrows))
 (BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n');wb=Workbook();wb.remove(wb.active)
 def sheet(name,rows):
  ws=wb.create_sheet(name);keys=list(dict.fromkeys(k for r in rows for k in r));ws.append(keys)
  for r in rows:ws.append([json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(list,dict)) else r.get(k) for k in keys])
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for name,rr in [('材料汇总',summaries),('起点到最终',comparisons),('分组汇总',aggregate),('14候选开发轨迹',searchrows),('确认和对照端点',endpointrows)]:sheet(name,rr)
 wb.save(BASE/'results.xlsx')
 data={m:load(BASE/'complete'/f'{m}.json') for m in MATERIALS};(BASE/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False).encode(),mtime=0))
 dump(BASE/'complete.json',dict(success=True,one_holdout_open=True,materials=MATERIALS,scoring_sha256=sha(BASE/'scoring/results.json'),artifacts_sha256={n:sha(BASE/n) for n in ['RESULTS.md','summary.json','results.xlsx','receipts.json.gz']}))
if __name__=='__main__':main()
