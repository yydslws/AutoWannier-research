from pathlib import Path
import json,sys,hashlib,shutil,itertools
import numpy as np
D=Path(__file__).resolve().parent;SOURCE=D.parent/'multistart-omega-dev-20261120';NEAR=D.parent/'scdm-near-gauge-dev-20261120';ROOT=SOURCE/'code';REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/multistart-omega'
reg=json.loads((SOURCE/'registration.json').read_text());manifest=json.loads((D/'source-manifest.json').read_text())
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
import h5py
old_audits={(r['material'],r['seed']):r for r in json.loads((DEST/'diagonal-results.json').read_text())['original_endpoints']}
qfile=ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json';q=np.array(json.loads(qfile.read_text()));assert len(q)==224
results={};stage_rows=[];paired_rows=[];gradient_rows=[];band_rows=[];paired={};stats_rows=[];roundtrip={};hashes={};initial_checks={}
paired_gauge_checks=json.loads((D/'paired-gauge-check.json').read_text())
assert len(paired_gauge_checks)==14 and max(r['gauge_fro_error'] for r in paired_gauge_checks)<1e-14
kinds=['all_target','Ef_pm2','outside_Ef_pm2'];names=['direct']+[f'global-{s}' for s in range(2026112001,2026112007)]
for m in ['ZrS2','GaS']:
 meta=reg['materials'][m];cfg=dict(meta['grids']['16']['B']);cfg.pop('mlwf_initial_global_seed',None)
 for fn,h in meta['input_sha256'].items():assert hashlib.sha256((Path(meta['inputs'])/fn).read_bytes()).hexdigest()==h
 ao=AO(meta['inputs']);o=cfg['common_target_offset'];n=cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n]
 for name in names:
  out=D/'runs'/m/name;r=json.loads((out/'report.json').read_text());stage1=json.loads((out/'stage1.json').read_text());seed=r['seed'];assert json.loads((out/'config.json').read_text())==cfg
  assert r['subspace_change']<1e-8 and r['frozen_projector_error']<1e-8
  assert r['scdm']['selected']['columns']==reg['jobs'][m+'-B16']['expected_columns'];assert np.allclose(r['scdm']['anchor_point'],reg['jobs'][m+'-B16']['expected_anchor'])
  if name=='direct':
   olddir=NEAR/'runs'/m/'direct';old=json.loads((olddir/'report.json').read_text());oldmetrics=json.loads((DEST/'scdm-near-results.json').read_text())['new_endpoints'][m+'/direct']['metrics']
   oldomega=old['final']['Omega'];oldmin=old['final']['global_min_abs_Nnn'];oldcount=old['final']['total_count_below_1e_minus6'];oldgradient=old['gradient'];oldseconds=old['MLWF_seconds']
   with h5py.File(olddir/'initial-gauge.h5') as f:oldQ=read_complex(f['Q']).T
   initialomega=old['initial']['Omega']
  else:
   olddir=SOURCE/'runs'/f'{m}-B16'/str(seed);old=json.loads((olddir/'receipt.json').read_text());oldmetrics=old['metrics'];a=old_audits[(m,seed)];oldomega=old['Omega'];oldmin=a['global_min_abs_Nnn'];oldcount=a['total_count_below_1e_minus6'];oldgradient=old['gradient'];oldseconds=old['MLWF_seconds'];initialomega=None
  with h5py.File(out/'initial-gauge.h5') as f:Q=read_complex(f['Q']).T
  assert np.linalg.norm(Q.conj().T@Q-np.eye(len(Q)))<1e-10
  if name=='direct':assert np.linalg.norm(Q-oldQ)<1e-15 and np.isclose(initialomega,r['initial']['Omega'],atol=1e-9)
  else:
   # The standalone paired-gauge check reproduces the unchanged original RNG/SVD expression.
   assert any(c["material"]==m and c["seed"]==seed and c["gauge_fro_error"]<1e-14 for c in paired_gauge_checks)
  initial_checks[f'{m}/{name}']=dict(initial_Omega=r['initial']['Omega'],gauge_unitarity_error=float(np.linalg.norm(Q.conj().T@Q-np.eye(len(Q)))))
  assert abs(r['validation']['spread_decomposition_residual'])<1e-8 and min(x['absolute_error'] for x in r['validation']['finite_differences'])<1e-7
  for stage in ['initial','stage1','final']:
   a=r[stage];assert a['orthonormality_error']<1e-8
   assert abs(a['Omega']-a['Omega_I']-a['Omega_OD']-a['Omega_D'])<1e-9
  assert abs(r['stage1']['Omega_I']-r['initial']['Omega_I'])<1e-8
  assert abs(r['final']['Omega_I']-r['initial']['Omega_I'])<1e-8
  model=Model(out,mesh=16);r['metrics']=metrics(ref,model.bands(q)[:,:n],ao.ef)
  ks=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
  with h5py.File(out/'H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
  delta=float(np.max(abs(model.bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
  assert delta<1e-9;roundtrip[f'{m}/{name}']=delta
  for p in out.iterdir():
   if p.is_file():hashes[str(p.relative_to(D))]=hashlib.sha256(p.read_bytes()).hexdigest()
  results[f'{m}/{name}']=r
  for stage,label,seconds,stop in [('stage1','OD阶段结束',r['stage1_seconds'],stage1['stop']),('final','完整Ω结束',r['stage2_seconds'],r['stop'])]:
   a=r[stage];stage_rows.append([m,name,label,a['Omega'],a['Omega_OD'],a['Omega_I'],a['Omega_D'],a['full_gradient'],a['OD_gradient'],a['global_min_abs_Nnn'],a['total_count_below_1e_minus6'],seconds,stop])
  newerr=[r['metrics'][k]['RMS_meV'] for k in kinds];olderr=[oldmetrics[k]['RMS_meV'] for k in kinds]
  paired_rows.append([m,name,oldomega,r['final']['Omega'],r['final']['Omega']-oldomega,oldmin,r['final']['global_min_abs_Nnn'],oldcount,r['final']['total_count_below_1e_minus6']]+olderr+newerr+[newerr[0]-olderr[0]])
  gradient_rows.append([m,name,oldgradient,r['stage1']['full_gradient'],r['final']['full_gradient'],oldseconds,r['stage1_seconds'],r['stage2_seconds'],'是' if r['converged'] else '否'])
  band_rows.append([m,name]+r['metrics']['per_band_RMS_meV'])
  paired[f'{m}/{name}']=dict(old_Omega=oldomega,new_Omega=r['final']['Omega'],old_min_N=oldmin,new_min_N=r['final']['global_min_abs_Nnn'],old_nearzero_count=oldcount,new_nearzero_count=r['final']['total_count_below_1e_minus6'],old_errors=oldmetrics,new_errors=r['metrics'],old_gradient=oldgradient,new_gradient=r['final']['full_gradient'])
 for cohort,ids in [('direct',['direct']),('global6',names[1:])]:
  rr=[paired[f'{m}/{name}'] for name in ids];stats_rows.append([m,cohort,len(rr),float(np.mean([r['old_Omega'] for r in rr])),float(np.mean([r['new_Omega'] for r in rr])),float(np.mean([r['old_errors']['all_target']['RMS_meV'] for r in rr])),float(np.mean([r['new_errors']['all_target']['RMS_meV'] for r in rr])),sum(r['old_nearzero_count']>0 for r in rr),sum(r['new_nearzero_count']>0 for r in rr),sum(r['new_errors']['all_target']['RMS_meV']<r['old_errors']['all_target']['RMS_meV'] for r in rr)])
lines=['# Ω_OD预优化后接完整Ω：逐起点对照','','仅用开发集；[定义和预登记参数](TWO-STAGE-SUMMARY.md)。每材料直接SCDM及原全局随机种子2026112001–06，第一段200秒OD、第二段600秒完整Ω。表中梯度为原SCDM方基中的投影无穷范数；同一行列出OD与完整Ω梯度，避免混淆。所有时间为实际秒数，优化器提前停止不等同梯度收敛。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.10g}'
 return str(x).replace('|','&#124;')
def table(title,heads,rows):
 tables[title]=(heads,rows);lines.extend(['','## '+title,'','| '+' | '.join(map(fmt,heads))+' |','|'+'|'.join(['---']*len(heads))+'|']);lines.extend('| '+' | '.join(map(fmt,row))+' |' for row in rows)
table('两段终点完整指标',['材料','起点','阶段','完整Ω Å²','Ω_OD','Ω_I','Ω_D','完整Ω梯度','OD梯度','最小|Nnn|','<1e-6个数','实际秒','停止原因'],stage_rows)
table('与原单段逐起点配对',['材料','起点','原Ω','两段最终Ω','ΔΩ','原最小|Nnn|','两段最小|Nnn|','原近零数','两段近零数','原全目标RMS','原Ef±2 RMS','原其余RMS','两段全目标RMS','两段Ef±2 RMS','两段其余RMS','全目标ΔRMS meV'],paired_rows)
table('梯度和实际预算配对',['材料','起点','原完整Ω梯度','OD阶段后完整Ω梯度','两段终点完整Ω梯度','原单段秒','OD阶段秒','完整Ω阶段秒','最终梯度收敛'],gradient_rows)
table('直接起点与六随机起点的描述汇总',['材料','起点组','次数','原Ω均值','两段Ω均值','原全目标RMS均值','两段全目标RMS均值','原近零终点数','两段近零终点数','全目标误差降低次数'],stats_rows)
for m in ['ZrS2','GaS']:
 cfg=reg['materials'][m]['grids']['16']['B'];n=cfg['common_target_count'];o=cfg['common_target_offset']
 for start in range(0,n,8):table(f'{m}逐带{start+1}–{min(n,start+8)}',['材料','起点']+[f'T{i+1}/AO{o+i+1} RMS meV' for i in range(start,min(n,start+8))],[r[:2]+r[2+start:2+min(n,start+8)] for r in band_rows if r[0]==m])
lines.extend(['','两段与原单段并非等总计算时间对比：原为600秒，本次多了最多200秒OD。Ω_OD光滑不表示第二段完整Ω不存在近零奇点。未按误差挑选或排除终点。'])
lines.append('\n本组14次第一段结束均无|N_nn|<1e-6记录，第二段最终12/14次重新出现，全部未达到完整Ω梯度阈值。原六随机起点中，ZrS2全目标RMS均值14.4844→6.85118 meV，近零终点3/6→5/6；GaS均值8.61826→66.3705 meV，近零终点0/6→5/6。本批结果没有显示200秒OD预优化能防止完整Ω阶段再次卡住。\n')
(DEST/'TWO-STAGE-RESULTS.md').write_text('\n'.join(lines)+'\n')
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
dump(DEST/'two-stage-results.json',dict(endpoints=results,paired=paired,summary=stats_rows,stage1_budget_seconds=200,stage2_budget_seconds=600))
dump(DEST/'two-stage-validation.json',dict(original_source_sha256=manifest,new_source_sha256=hashes,training_roundtrip_max_abs_eV=roundtrip,initial_checks=initial_checks,paired_initial_gauge_checks=paired_gauge_checks,original_files_unchanged=True,solver_files_unchanged=True,preflight={m:json.loads((D/f'{m}-OD-preflight.json').read_text()) for m in ['ZrS2','GaS']},endpoints=len(results),development_points=len(q)))
from openpyxl import Workbook
wb=Workbook();wb.remove(wb.active)
for i,(title,(heads,rows)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
wb.save(DEST/'two-stage-OD.xlsx')
for src,dst in [('solve.jl','two-stage-solve.jl'),('od.jl','two-stage-od.jl'),('report.py','two-stage-report.py'),('launch.py','two-stage-launch.py'),('check-paired-gauges.jl','two-stage-check-paired-gauges.jl')]:shutil.copy2(D/src,DEST/dst)
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
assert len(results)==14
print('PASS 14 paired endpoints; OD decomposition/gradient and Fourier checks; unchanged sources',flush=True)
print(json.dumps(stats_rows,indent=2),flush=True)
