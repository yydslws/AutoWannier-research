from pathlib import Path
import json,hashlib,shutil,sys,itertools
import numpy as np
D=Path(__file__).resolve().parent;SOURCE=D.parent/'multistart-omega-dev-20261120';ROOT=SOURCE/'code';REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/multistart-omega'
reg=json.loads((SOURCE/'registration.json').read_text());manifest=json.loads((D/'source-manifest.json').read_text())
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
import h5py
old=[]
for m in ['ZrS2','GaS']:old+=json.loads((D/f'{m}-endpoint-audit.json').read_text())
assert len(old)==12
decompositions=[]
for m in ['ZrS2','GaS']:decompositions+=json.loads((D/f'{m}-gradient-decomposition.json').read_text())
summaries=[];wfrows=[];positions=[];restartrows=[];restarts={};gradientrows=[];bandrows=[];roundtrips={}
def add_audit(label,r,material,seed):
 for w in r['per_WF']:
  p=w['min_position'];wfrows.append([material,seed,label,w['wf'],w['min_abs_Nnn'],w['count_below_1e_minus6'],p['k_index'],str(p['k']),p['neighbor_index'],str(p['b']),p['target_k_index'],p['phase']])
  assert len(w['below_positions'])==w['count_below_1e_minus6']
  for p in w['below_positions']:positions.append([material,seed,label,w['wf'],p['k_index'],str(p['k']),p['neighbor_index'],str(p['b']),p['target_k_index'],str(p['target_k']),p['abs_Nnn'],p['phase']])
 assert sum(w['count_below_1e_minus6'] for w in r['per_WF'])==r['total_count_below_1e_minus6']
for r in old:
 summaries.append([r['material'],r['seed'],r['Omega'],r['stored_gradient'],r['global_min_abs_Nnn'],r['total_count_below_1e_minus6'],r['directed_link_count'],r['reconstruction_error']]);add_audit('原终点',r,r['material'],r['seed'])
meta=reg['materials']['ZrS2'];cfg=meta['grids']['16']['B'];qfile=ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json';q=np.array(json.loads(qfile.read_text()));assert len(q)==224
ao=AO(meta['inputs']);o=cfg['common_target_offset'];n=cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n]
for seed in [2026112001,2026112002,2026112004]:
 out=D/'restarts'/str(seed);r=json.loads((out/'report.json').read_text());start=json.loads((out/'start.json').read_text())
 assert r['subspace_change']<1e-8 and r['frozen_projector_error']<1e-8 and r['final']['orthonormality_error']<1e-8
 model=Model(out,mesh=16);result=metrics(ref,model.bands(q)[:,:n],ao.ef);r['metrics']=result;r['start']=start
 ks=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
 with h5py.File(out/'H_k_wann.h5') as hf:h=read_complex(hf['H_k_wann']).transpose(0,2,1)
 delta=float(np.max(abs(model.bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
 assert delta<1e-9;roundtrips[str(seed)]=delta
 for stage,label in [('after_perturb','扰动后起点'),('final','续跑终点')]:add_audit(label,r[stage],'ZrS2',seed)
 original=next(x for x in old if x['material']=='ZrS2' and x['seed']==seed);assert np.isclose(original['Omega'],r['before']['Omega'])
 for stage,grad in [('before',start['baseline_gradient_endpoint_basis']),('after_perturb',start['perturbed_gradient_endpoint_basis']),('final',r['gradient_endpoint_basis'])]:
  a=r[stage];gradientrows.append([seed,stage,a['Omega'],a['global_min_abs_Nnn'],a['total_count_below_1e_minus6'],grad])
 restartrows.append([seed,start['epsilon'],start['Q_minus_I_opnorm'],r['before']['Omega'],r['after_perturb']['Omega'],r['final']['Omega'],r['gradient_endpoint_basis'],'是' if r['converged'] else '否',r['MLWF_seconds'],r['stop']]+[result[k]['RMS_meV'] for k in ['all_target','Ef_pm2','outside_Ef_pm2']])
 bandrows.append([seed]+result['per_band_RMS_meV']);restarts[str(seed)]=r
lines=['# N对角元审计与小扰动续跑','','口径和预先固定的扰动规则见 [DIAGONAL-SUMMARY.md](DIAGONAL-SUMMARY.md)。12个原终点U均已保存，未重跑。逐WF最小值覆盖全部有向(k,b)，严格<1e-6；反向记录不合并。所有阈值以下位置列在末表和JSON。坐标为分数倒格坐标，b为Cartesian倒空间向量；索引1起始。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.10g}'
 return str(x).replace('|','/')
def table(title,headers,rows):
 tables[title]=(headers,rows);lines.extend(['','## '+title,'','| '+' | '.join(h.replace('|','&#124;') for h in headers)+' |','|'+'|'.join(['---']*len(headers))+'|']);lines.extend('| '+' | '.join(map(fmt,row))+' |' for row in rows)
table('12个原终点汇总',['材料','种子','Ω Å²','原收据梯度∞范数','全WF最小|Nnn|','<1e-6个数','有向链接数','W_AO重建误差'],summaries)
table('近零链接的梯度贡献（原终点基）',['材料','种子','完整投影梯度∞范数','近零项投影梯度∞范数','其余项投影梯度∞范数','完整梯度Fro范数','近零项梯度Fro范数','其余项梯度Fro范数','分解重建误差'],[[r[k] for k in ['material','seed','full_projected_gradient_inf','nearzero_projected_gradient_inf','other_projected_gradient_inf','full_projected_gradient_Fro','nearzero_projected_gradient_Fro','other_projected_gradient_Fro','Euclidean_gradient_reconstruction_error']] for r in decompositions])
table('三个小扰动续跑',['种子','epsilon','||Q-I||₂','原Ω','扰动后Ω','续跑Ω','终点基梯度∞范数','梯度收敛','MLWF秒','停止原因','全目标RMS meV','Ef±2 RMS meV','其余RMS meV'],restartrows)
table('同一终点基下的梯度与近零N比较',['种子','阶段','Ω','最小|Nnn|','<1e-6个数','终点基梯度∞范数'],gradientrows)
for start in [0,7]:table(f'续跑逐带误差{start+1}–{start+7}',['种子']+[f'T{i+1}/AO{i+5} RMS meV' for i in range(start,start+7)],[r[:1]+r[1+start:1+start+7] for r in bandrows])
table('每个WF的最小N及位置（原终点与续跑）',['材料','种子','阶段','WF','最小|Nnn|','<1e-6个数','最小位置k序号','k','邻居序号','b','目标k序号','相位rad'],wfrows)
table('全部低于1e-6的位置',['材料','种子','阶段','WF','k序号','k','邻居序号','b','目标k序号','目标k','|Nnn|','相位rad'],positions)
lines.append('\n三个高Ω原终点均有一对近零有向记录（001/WF2、002/WF6、004/WF4），其余9个终点没有；梯度分解表明三个终点的大梯度由这些近零项主导。小扰动后近零记录暂时消失，但续跑终点均再次出现，Ω分别为92.7073、172.5187、82.5119，均未降到约56。001/004分别在80.74/106.67秒触发优化器停止条件，实际梯度未收敛；002用完600秒预算。这支持本组三个终点的近零分母诊断，但单次小扰动未能解卡。\n')
(DEST/'DIAGONAL-DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n')
result=dict(gradient_decomposition=decompositions,original_endpoints=old,restarts=restarts,threshold=1e-6,strict_threshold=True,directed_links=True,no_solver_change=True,no_original_endpoint_rerun=True)
(DEST/'diagonal-results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
checks=dict(original_endpoint_files_unchanged=len(manifest),original_endpoint_sha256=manifest,original_endpoint_count=len(old),WF_original_rows=sum(len(r['per_WF']) for r in old),restart_count=len(restarts),training_roundtrip_max_abs_eV=roundtrips,subspace_and_frozen_constraints_verified=True,development_points=len(q))
(DEST/'diagonal-validation.json').write_text(json.dumps(checks,indent=2)+'\n')
from openpyxl import Workbook
wb=Workbook();wb.remove(wb.active)
for i,(title,(heads,rows)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='E2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
wb.save(DEST/'N-diagonal-diagnostics.xlsx')
shutil.copy2(D/'gradient-decomposition.jl',DEST/'diagonal-gradient-decomposition.jl');shutil.copy2(D/'diagnose.jl',DEST/'diagonal-diagnose.jl');shutil.copy2(D/'report.py',DEST/'diagonal-report.py')
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
print('PASS',len(old),'original endpoints;',len(wfrows),'WF rows;',len(positions),'below-threshold locations;',len(restarts),'restarts',flush=True)
for r in restartrows:print(r,flush=True)
