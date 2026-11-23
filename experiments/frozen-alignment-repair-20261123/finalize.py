from common import *
import gzip

def fmt(v):return f'{v:.7g}' if isinstance(v,float) else str(v)
def main():
 reg=load(HERE/'registration.json');summary={};allrows={};lines=['# 冻结对齐 SVD 幺正补全：开发集验证','',
 '仅使用固定训练网格和 224 个开发点，没有读取或评估任何留出点。开关 `scdm_frozen_allow_rank_deficient_alignment` 默认关闭；打开后以完整 SVD 的 L R† 放行冻结对齐 Q′X 的数值秩不足，零奇异方向任意幺正补齐，保持原冻结完成子空间。其他秩/容量/约束检查仍保留。','',
 '## GaSe A','', '|冻结窗|种子|关闭时构造|开启时构造|收敛|Ω_log|开发 RMS meV|近 Ef RMS meV|最大误差 meV|MLWF 秒|补全 k 点|','|---|---|---|---|---|---:|---:|---:|---:|---:|---|']
 failures=[]
 for m in reg['materials']:
  complete=load(BASE/'complete'/f'{m}.json');rows=complete['rows'];assert len(rows)==(6 if m=='GaSe' else 3)
  allrows[m]=rows
  assert sha(BASE/'development'/m/'spectra.npz')==reg['materials'][m]['development_sha256']
  for row in rows:
   path=BASE/'runs'/m/(row['variant'] or 'paired')/str(row['seed'])
   if row['failed']:failures.append(dict(material=m,seed=row['seed'],variant=row['variant'],error=row.get('error')))
   for mode in ['off','on']:
    r=row.get(mode)
    if r and not r['failed']:
     assert config_sha(load(path/mode/'config.json'))==r['config_sha256']
     for n,h in r['endpoint_sha256'].items():assert sha(path/mode/'model'/n)==h
     assert all(0<=v<1e-8 for v in r['constraints'].values())
     assert r['converged']==(r['gradient']<=1e-6)
  if m=='GaSe':
   by={}
   for v in ['original','lower_changed']:
    rr=[x for x in rows if x['variant']==v];valid=[x['on'] for x in rr if 'on' in x and not x['on']['failed']]
    by[v]=dict(constructed=len(valid),converged=sum(x['converged'] for x in valid),mean_dev_RMS=float(np.mean([x['metrics']['all_target']['RMS_meV'] for x in valid])) if valid else None,mean_mlwf_seconds=float(np.mean([x['mlwf_seconds'] for x in valid])) if valid else None)
    for x in rr:
     r=x.get('on',{});met=r.get('metrics',{});near=met.get('Ef_pm2');lines.append('|'+ '|'.join(fmt(t) for t in [v,x['seed'],x.get('construction',{}).get('off_constructed'),not r.get('failed',True),r.get('converged'),r.get('Omega_log'),met.get('all_target',{}).get('RMS_meV'),near['RMS_meV'] if near else None,met.get('all_target',{}).get('max_meV'),r.get('mlwf_seconds'),r.get('completion_k_indices')])+'|')
   summary[m]=by
  else:
   summary[m]=dict(pairs=len(rows),unchanged=sum(r.get('unchanged',False) for r in rows),construction_bitwise_equal=all(r.get('construction',{}).get('bitwise_equal',False) for r in rows),completion_used=any(r.get('construction',{}).get('completion_k_indices') for r in rows),rows=[dict(seed=r['seed'],off=r.get('off'),on=r.get('on'),unchanged=r.get('unchanged'),scalar_comparison=r.get('scalar_comparison'),endpoint_comparison=r.get('endpoint_comparison')) for r in rows])
 lines+=['','关闭侧的失败发生在 MLWF 随机规范初始化前，因此与种子无关。补全只改变规范，不修改冻结窗或选列；约束与开发集误差在上述新端点上独立核验。逐种子残差、停止原因、奇异对齐审计和输入/输出哈希见 receipts.json.gz。','', '## 其余 11 个材料配对验证','',
 '先验证开启/关闭构造的 U 逐元素完全相同，且没有触发秩不足补全。关闭侧原 600 s 预算运行完成后，开启侧用同一初态重放关闭侧的实际迭代步数（1800 s 安全上限），消除时限截止抖动。该对照验证开关对算法结果的影响，不是开启/关闭两侧同墙钟预算的性能比较。','',
 '|材料|配置来源|完全相同配对数/3|构造逐元素相同|触发补全|关闭侧均值开发 RMS|开启侧均值开发 RMS|','|---|---|---:|---|---|---:|---:|']
 for m,r in summary.items():
  if m=='GaSe':continue
  rows=allrows[m];mean=lambda side:float(np.mean([x[side]['metrics']['all_target']['RMS_meV'] for x in rows if side in x and not x[side]['failed']])) if any(side in x and not x[side]['failed'] for x in rows) else None
  lines.append('|'+ '|'.join(fmt(v) for v in [m,reg['materials'][m]['source'],str(r['unchanged'])+'/3',r['construction_bitwise_equal'],r['completion_used'],mean('off'),mean('on')])+'|')
 lines+=['','“完全相同”同时要求 U、H_k、W_AO 数组逐元素相同，迭代次数、Ω、梯度、收敛判定、约束与开发集指标全部相同。时间和停止原因不要求相同（重放侧可能以迭代上限停止）。','', '## 方法规则更新','',
 '后续每个配置独立运行 4 个固定全局随机规范种子：2026112211、2026112212、2026112213、2026112314。所有通过物理约束的有限终点中取最终 Ω_log 最小者，不按误差或收敛标记先筛；同分按种子登记顺序，全部失败则配置失败。选中未收敛终点明确标记。规则已写入 methods/scdm_entanglement.md 和 methods/README.md。本轮按用户指定用 3 种子验证开关，不改写历史 3/8 种子实验。','',
 'Ω 最小不是插值误差最小的保证，四种子规则也不是对前一轮的统计结论修正；它是明确登记的后续操作规则。不同 nw 的配置不能直接按未归一化 Ω 混排。','', '## 核验','',f'失败/差异配对：{len(failures)}。完整记录在 audit.json；不因失败更换种子、冻结窗或列。']
 dump(BASE/'summary.json',summary);dump(BASE/'audit.json',dict(holdout_accessed=False,materials=12,GaSe_endpoints=6,other_material_pairs=33,failures=failures,registration_sha256=sha(HERE/'registration.json'),source=load(BASE/'source.json'),all_constraints_and_endpoint_hashes_verified=True))
 (BASE/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(allrows,ensure_ascii=False,allow_nan=False).encode(),mtime=0));(BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
 dump(BASE/'complete.json',dict(holdout_accessed=False,failures=len(failures),artifacts_sha256={n:sha(BASE/n) for n in ['RESULTS.md','summary.json','audit.json','receipts.json.gz']}))
if __name__=='__main__':main()
