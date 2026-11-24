"""Training-only all-AO Lowdin decomposition of the top two registered target bands."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
B=Path(__file__).resolve().parent;D=B.parent
C=D/'ao-target-coverage-20261123';R=D/'no-scan-dev-20261124';P=R/'projectability-training'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
meta_by={x['material']:x for x in load(P/'projection-orbitals.json')}
materials=load(R/'protocol.json')['materials'];rows=[];aorows=[];summaries=[];hashes={};checks=[];mins=[]
for m in materials:
 run=load(R/m/'run.json');meta=load(C/f'{m}.json');assert meta['input_sha256']==run['input_sha256']
 for name,h in run['input_sha256'].items():
  path=Path(run['inputs'])/name;assert sha(path)==h;hashes[str(path)]=h
 for path in [C/f'{m}.json',C/f'{m}-weights.npz',P/f'{m}-projectability.npz',P/'projection-orbitals.json',R/m/'run.json']:
  hashes[str(path)]=sha(path)
 data=np.load(C/f'{m}-weights.npz');w=data['lowdin_weights'];k=data['kpoints'];assert np.array_equal(k,np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)]))
 o,n=run['target_offset'],run['target_count'];cols=np.array([o+n-2,o+n-1])-meta['target_offset'];assert (cols>=0).all() and (cols<w.shape[2]).all()
 top=w[:,:,cols];assert top.shape==(256,w.shape[1],2)
 ids=np.array(meta_by[m]['AO_indices_1based'])-1;selected=set(ids.tolist());pp=top[:,ids,:].sum(axis=1);p=np.load(P/f'{m}-projectability.npz')['projectability'][:,-2:]
 norm=float(np.max(abs(top.sum(axis=1)-1)));diff=float(np.max(abs(pp-p)));assert norm<1e-10 and diff<1e-12
 cover=[]
 for s in meta['shell_weights']:cover.extend(s['AO_indices_1based'])
 assert sorted(cover)==list(range(1,w.shape[1]+1))
 # Element/angular/radial shell rows include every atom of that element and all m components.
 for j in range(2):
  missing=[];shellsum=0
  for s in meta['shell_weights']:
   ii=np.array(s['AO_indices_1based'])-1;flags=[i in selected for i in ii];assert all(flags) or not any(flags)
   mean=float(top[:,ii,j].sum(axis=1).mean());shellsum+=mean
   row=dict(material=m,target_band=n-1+j,from_top=2-j,absolute_PAO_band=o+n-1+j,shell=s['shell'],AO_count=len(ii),selected=all(flags),BZ_mean=mean,AO_indices_1based=' '.join(map(str,s['AO_indices_1based'])))
   rows.append(row)
   if not all(flags):missing.append(row)
  assert abs(shellsum-1)<1e-10
  for rank,x in enumerate(sorted(missing,key=lambda x:-x['BZ_mean']),1):x['missing_rank']=rank
  for x in rows:
   if 'missing_rank' not in x:x['missing_rank']=0
  topmissing=sorted(missing,key=lambda x:-x['BZ_mean'])[:5]
  summaries.append(dict(material=m,target_band=n-1+j,from_top=2-j,absolute_PAO_band=o+n-1+j,selected_BZ_mean=float(pp[:,j].mean()),selected_mesh_min=float(pp[:,j].min()),missing_BZ_mean=float(1-pp[:,j].mean()),top_missing=[dict(shell=x['shell'],BZ_mean=x['BZ_mean']) for x in topmissing]))
  # Atom-specific complete magnetic-component AO weights, with explicit 1-based global AO index.
  types=[list(map(int,line.split())) for line in (Path(run['inputs'])/'orbital_types.dat').read_text().splitlines()];els=np.loadtxt(Path(run['inputs'])/'element.dat',dtype=int,ndmin=1);offset=0
  for atom,(el,shells) in enumerate(zip(els,types),1):
   radial={}
   for angular in shells:
    radial[angular]=radial.get(angular,0)+1
    shellname=next(s['shell'] for s in meta['shell_weights'] if offset+1 in s['AO_indices_1based'])
    for component in range(2*angular+1):
     ix=offset+component
     aorows.append(dict(material=m,target_band=n-1+j,absolute_PAO_band=o+n-1+j,atom_1based=atom,atomic_number=int(el),shell=shellname,component_1based=component+1,AO_1based=ix+1,selected=ix in selected,BZ_mean=float(top[:,ix,j].mean())))
    offset+=2*angular+1
  assert offset==w.shape[1]
 checks.append(dict(material=m,training_points=256,top_band_cache_columns_0based=cols.tolist(),normalization_error_max=norm,registered_projection_difference_max=diff,all_AOs_partitioned=True))
 np.savez_compressed(B/f'{m}-top-two-all-AO.npz',kpoints=k,lowdin_weights=top,absolute_band_indices_1based=[o+n-1,o+n])
 mins.append(dict(material=m,highest_target_band=n,mean=float(pp[:,-1].mean()),mesh_min=float(pp[:,-1].min())))
base={'GaS','GaSe','GaTe','InSe','hBN'};wanted=base|{'HfS2'}
positive=[x for x in mins if x['material'] in wanted];negative=[x for x in mins if x['material'] not in wanted]
lo=max(positive,key=lambda x:x['mesh_min']);hi=min(negative,key=lambda x:x['mesh_min']);threshold=.1
assert lo['mesh_min']<threshold<=hi['mesh_min']
for x in mins:
 x.update(desired_scan=x['material'] in wanted,prediction_scan_at_0p1=x['mesh_min']<threshold,original_mean_rule_scan=x['mean']<.25)
 assert x['desired_scan']==x['prediction_scan_at_0p1']
csvwrite(B/'shell-weights.csv',rows);csvwrite(B/'all-AO-mean-weights.csv',aorows);csvwrite(B/'minimum-threshold-16.csv',mins)
dump(B/'top-missing.json',summaries)
dump(B/'minimum-threshold.json',dict(definition='min over original 256 training k of highest target band selected Lowdin weight',decision='scan if minimum < t',desired_scan=sorted(wanted),strict_feasible_lower_exclusive=lo,feasible_upper_inclusive=hi,example_threshold=threshold,example_correct=16,materials=16,posthoc=True,registered_mean_threshold_unchanged=.25,holdout_accessed=False))
dump(B/'audit.json',dict(materials=materials,bands=32,checks=checks,input_hashes=hashes,training_only=True,new_eigenproblems=0,new_MLWF=False,development_read=False,holdout_read=False))
lines=['# 最高两条目标带的缺失投影成分（训练数据）','','仅使用既有16×16×1训练网格的AO Löwdin权重缓存；每个k按能量排序，目标沿用当前登记区间。没有新本征求解、MLWF、开发误差或留出读取。权重定义为 |S^(1/2)C|²，对256点等权平均。元素/l/径向壳层合并同元素所有原子及磁分量；r1/r2是AO径向序号，不是主量子数，Hf f(r1)不能称为显式4f半芯。','','完整32条目标带的所有壳层见 `shell-weights.csv`，逐原子/逐AO均值见 `all-AO-mean-weights.csv`；逐k、全AO的原始切片NPZ存于服务器数据根。未选成分百分比以整个归一化态为分母，不是以缺失部分为分母。','','## 重点与对照材料','','|材料|目标带（N为最高）|已选投影均值|缺失总量|最大未选壳层（占整个态的百分比，前5）|','|---|---|---:|---:|---|']
focus=['HfS2','HfSe2','GaS','GaSe','GaTe','InSe','hBN','ZrS2','ZrSe2']
for m in focus:
 for x in sorted([x for x in summaries if x['material']==m],key=lambda x:x['from_top']):
  label='N' if x['from_top']==1 else 'N−1';missing='；'.join(f"{s['shell']} {100*s['BZ_mean']:.3f}%" for s in x['top_missing'])
  lines.append(f"|{m}|{label}={x['target_band']}|{x['selected_BZ_mean']:.6f}|{x['missing_BZ_mean']:.6f}|{missing}|")
lines+=['','HfS2/HfSe2的最高两带都有显著配体d、Hf第二径向d及Hf f极化成分。Zr对照也有约12%–17%的第二径向d，说明缺失径向d成分本身不能区分Hf/Zr；Hf多出的f极化成分及局部投影低谷值得关注，但此分解不证明误差因果。主族材料最高带的已选s+p仅约6%–20%，其大部分权重落在未选配体d、更高径向p或阳离子d；hBN最高带以B第二径向p为主。','', '## 用最高带最小投影度筛出HfS2','','目标分组固定为原扫描组GaS/GaSe/GaTe/InSe/hBN加HfS2，其余10种维持不扫描。训练数据上存在单阈值：', '',f"**{lo['mesh_min']:.12f} < t ≤ {hi['mesh_min']:.12f}**；下边界来自{lo['material']}，上边界来自{hi['material']}。例如 t=0.1 可恰好得到这6种材料，16/16符合上述期望分组。严格 `<` 使下边界不包含、上边界包含。", '', '|材料|最高带均值|最高带256点最小值|t=0.1|','|---|---:|---:|---|']
for x in sorted(mins,key=lambda x:x['mesh_min']):lines.append(f"|{x['material']}|{x['mean']:.9f}|{x['mesh_min']:.9f}|{'扫描' if x['prediction_scan_at_0p1'] else '不扫'}|")
lines+=['','这是对用户指定6/10分组的事后可分性核验，不是新增独立预测准确率，也不以训练投影证明扫描的因果收益。最小值是固定256点网格最小值，不是连续BZ严格下界。原最高带均值0.25规则及四材料前瞻预测保持不变。','', '全部16材料两条带的前5缺失壳层如下。','','|材料|目标带|已选投影均值|最大未选壳层（全态百分比）|','|---|---:|---:|---|']
for x in summaries:lines.append(f"|{x['material']}|{x['target_band']}|{x['selected_BZ_mean']:.6f}|"+'；'.join(f"{s['shell']} {100*s['BZ_mean']:.3f}%" for s in x['top_missing'])+'|')
lines+=['','服务器完整数据根：`'+str(B)+'`。`audit.json`记录输入/缓存哈希、AO分组完备性、逐态归一化和原投影逐k一致性。']
(B/'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:32]))
