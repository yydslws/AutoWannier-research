from pathlib import Path
import json,sys,hashlib,shutil,itertools
import numpy as np
D=Path(__file__).resolve().parent;SOURCE=D.parent/'multistart-omega-dev-20261120';ROOT=SOURCE/'code';REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/multistart-omega'
reg=json.loads((SOURCE/'registration.json').read_text());manifest=json.loads((D/'source-manifest.json').read_text());loops=json.loads((D/'vortex-loops.json').read_text())
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
import h5py
old_audits={ (r['material'],r['seed']):r for r in json.loads((DEST/'diagonal-results.json').read_text())['original_endpoints'] }
qfile=ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json';q=np.array(json.loads(qfile.read_text()));assert len(q)==224
runrows=[];initialrows=[];results={};compare=[];compare_data={};bandrows=[];roundtrip={};filehashes={};looprows=[];summaryloops=[];scalarrows=[];initial_gauge_validation={}
newnames=['direct']+[f'near-{s}' for s in range(2026112101,2026112106)]
kinds=['all_target','Ef_pm2','outside_Ef_pm2']
for m in ['ZrS2','GaS']:
 meta=reg['materials'][m];cfg=dict(meta['grids']['16']['B']);cfg.pop('mlwf_initial_global_seed',None)
 for fn,h in meta['input_sha256'].items():assert hashlib.sha256((Path(meta['inputs'])/fn).read_bytes()).hexdigest()==h
 ao=AO(meta['inputs']);o=cfg['common_target_offset'];n=cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n]
 cohorts={'global6':[],'direct':[],'near5':[]}
 for seed in reg['seeds']:
  old=json.loads((SOURCE/'runs'/f'{m}-B16'/str(seed)/'receipt.json').read_text());a=old_audits[(m,seed)];r=dict(material=m,mode='global',seed=seed,final=a,gradient=old['gradient'],converged=old['converged'],MLWF_seconds=old['MLWF_seconds'],stop=old['stop'],metrics=old['metrics'])
  cohorts['global6'].append(r)
  runrows.append([m,'原全局随机',seed,r['final']['Omega'],r['gradient'],a['global_min_abs_Nnn'],a['total_count_below_1e_minus6']]+[r['metrics'][k]['RMS_meV'] for k in kinds]+['是' if r['converged'] else '否',r['MLWF_seconds'],r['stop']])
 for name in newnames:
  out=D/'runs'/m/name;r=json.loads((out/'report.json').read_text());start=json.loads((out/'start.json').read_text());r['start']=start
  assert json.loads((out/'config.json').read_text())==cfg and 'mlwf_initial_global_seed' not in cfg
  assert r['scdm']['selected']['columns']==reg['jobs'][m+'-B16']['expected_columns'];assert np.allclose(r['scdm']['anchor_point'],reg['jobs'][m+'-B16']['expected_anchor'])
  assert r['subspace_change']<1e-8 and r['frozen_projector_error']<1e-8 and r['final']['orthonormality_error']<1e-8
  with h5py.File(out/'initial-gauge.h5') as f:Q=read_complex(f['Q']).T
  norm=float(np.linalg.norm(Q-np.eye(len(Q)),2));unitarity=float(np.linalg.norm(Q.conj().T@Q-np.eye(len(Q))))
  assert unitarity<1e-10
  if name=='direct':assert norm<1e-15
  else:
   with h5py.File(out/'generator.h5') as f:H=read_complex(f['H']).T
   from scipy.linalg import expm
   assert np.linalg.norm(H-H.conj().T)<1e-12 and np.isclose(np.linalg.norm(H,2),1.) and np.linalg.norm(expm(.1j*H)-Q)<1e-12
  initial_gauge_validation[f'{m}/{name}']=dict(Q_minus_I_opnorm=norm,unitarity_error=unitarity)
  model=Model(out,mesh=16);r['metrics']=metrics(ref,model.bands(q)[:,:n],ao.ef)
  ks=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
  with h5py.File(out/'H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
  delta=float(np.max(abs(model.bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
  assert delta<1e-9;roundtrip[f'{m}/{name}']=delta
  for f in out.iterdir():
   if f.is_file():filehashes[str(f.relative_to(D))]=hashlib.sha256(f.read_bytes()).hexdigest()
  results[f'{m}/{name}']=r;cohorts['direct' if name=='direct' else 'near5'].append(r)
  runrows.append([m,'直接SCDM' if name=='direct' else 'SCDM附近',r['seed'],r['final']['Omega'],r['gradient'],r['final']['global_min_abs_Nnn'],r['final']['total_count_below_1e_minus6']]+[r['metrics'][k]['RMS_meV'] for k in kinds]+['是' if r['converged'] else '否',r['MLWF_seconds'],r['stop']])
  initialrows.append([m,name,start['epsilon'],start['Q_minus_I_opnorm'],r['initial']['Omega'],r['initial']['global_min_abs_Nnn'],r['initial']['total_count_below_1e_minus6']])
  bandrows.append([m,name]+r['metrics']['per_band_RMS_meV'])
 for cohort,rr in cohorts.items():
  picked=min(rr,key=lambda r:(r['final']['Omega'],r['seed']));vals=np.array([r['metrics']['all_target']['RMS_meV'] for r in rr]);ov=np.array([r['final']['Omega'] for r in rr]);row=dict(n=len(rr),converged=sum(r['converged'] for r in rr),Omega_mean=float(ov.mean()),Omega_min=float(ov.min()),Omega_max=float(ov.max()),error_mean=float(vals.mean()),error_std=float(vals.std(ddof=1)) if len(rr)>1 else None,error_min=float(vals.min()),error_max=float(vals.max()),minOmega_seed=picked['seed'],minOmega_errors={k:picked['metrics'][k]['RMS_meV'] for k in kinds},any_small_N_count=sum(r['final']['total_count_below_1e_minus6']>0 for r in rr))
  compare_data[f'{m}/{cohort}']=row;compare.append([m,cohort,row['n'],row['converged'],row['Omega_mean'],row['Omega_min'],row['Omega_max'],row['error_mean'],row['error_std'],row['error_min'],row['error_max'],row['minOmega_seed']]+list(row['minOmega_errors'].values())+[row['any_small_N_count']])
for group in loops:
 branches=[l['integer_branch'] for l in group['loops']];sums=[l['phase_sum_over_2pi'] for l in group['loops']]
 summaryloops.append([group['seed'],group['wf'],str(group['problem_link']),len(branches),min(branches),max(branches),min(sums),max(sums)])
 for i,l in enumerate(group['loops'],1):
  assert l['closure_error']<1e-8 and abs(l['integer_residual'])<1e-12
  assert abs(sum(l['edge_phases'])-l['phase_sum_rad'])<1e-12
  looprows.append([group['seed'],group['wf'],i,l['kind'],str(l['indices']),str(l['k']),str(l['edge_phases']),str(l['edge_abs_Nnn']),l['phase_sum_rad'],l['phase_sum_over_2pi'],l['Wilson_principal_phase_rad'],l['integer_branch'],l['min_abs_Nnn'],l['closure_error']])
scalar=json.loads((D/'scalar-winding.json').read_text())
for group in scalar:
 for i,l in enumerate(group['loops'],1):
  assert abs(l['integer_residual'])<1e-12
  scalarrows.append([group['seed'],group['wf'],i,l['kind'],str(l['indices']),str(l['fixed_b']),str(l['field_phases']),str(l['wrapped_phase_differences']),l['sum_rad'],l['winding'],l['min_abs_on_loop'],l['max_abs_wrapped_difference']])
lines=['# SCDM直接起点、附近扰动与局部相位回路','','仅用开发集，求解器未修改；[运行与回路定义](SCDM-NEAR-SUMMARY.md)。每材料直接SCDM一次、附近扰动五次，与原随机全局旋转六次对比。直接起点种子0仅为标签，不传任何随机初始化键。梯度均在各自初始SCDM方基中计算。小扰动H按算子范数归一，epsilon=0.1。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.10g}'
 return str(x).replace('|','&#124;')
def table(title,heads,rows):
 tables[title]=(heads,rows);lines.extend(['','## '+title,'','| '+' | '.join(map(fmt,heads))+' |','|'+'|'.join(['---']*len(heads))+'|']);lines.extend('| '+' | '.join(map(fmt,row))+' |' for row in rows)
table('全部新旧终点',['材料','起点','种子','Ω Å²','投影梯度∞范数','最小|Nnn|','<1e-6个数','全目标RMS meV','Ef±2 RMS meV','其余RMS meV','梯度收敛','MLWF秒','停止原因'],runrows)
table('新增起点审计',['材料','起点','epsilon','||Q-I||₂','初始Ω','初始最小|Nnn|','初始<1e-6个数'],initialrows)
table('按初始化方式对比',['材料','方式','次数','收敛数','Ω均值','Ω最小','Ω最大','全目标RMS均值meV','样本标准差meV','最小误差meV','最大误差meV','最小Ω种子','该种子全目标RMS','该种子Ef±2 RMS','该种子其余RMS','终点有近零N的次数'],compare)
lines.extend(['','global6为原全局随机旋转六次；direct是一次确定性直接SCDM；near5为五次0.1 rad附近扰动。最小Ω选择不使用误差。均值与波动只描述这一批初始化，不将直接SCDM与附近扰动合并当作六个同分布随机样本。'])
for m in ['ZrS2','GaS']:
 cfg=reg['materials'][m]['grids']['16']['B'];n=cfg['common_target_count'];o=cfg['common_target_offset']
 for start in range(0,n,8):table(f'{m}新运行逐带{start+1}–{min(n,start+8)}',['材料','起点']+[f'T{i+1}/AO{o+i+1} RMS meV' for i in range(start,min(n,start+8))],[r[:2]+r[2+start:2+min(n,start+8)] for r in bandrows if r[0]==m])
table('原问题WF局部回路汇总',['原种子','WF','问题链接k序号','回路数','最小整数分支','最大整数分支','最小S/2pi','最大S/2pi'],summaryloops)
lines.extend(['','回路均逆时针。adjacent_problem_link为近零链接两侧两个小三角形；one_ring_triangle为两端点邻居集合内其余最小三角形；hexagon_around_endpoint为围绕两端点的六边形。S是各边主值相位之和，Phi是Wilson回路乘积主值相位，整数分支m=(S−Phi)/(2pi)。S/(2pi)不是一般情形下必然量子化的涡旋数，m也依赖规范/分支。'])
table('只读原U的全部局部回路',['原种子','WF','回路序号','类型','k序号','k坐标','各边相位rad','各边|Nnn|','S rad','S/2pi','Phi rad','整数分支m','最小|Nnn|','闭合误差'],looprows)
lines.append('\n本批固定预算结果：ZrS2直接SCDM的全目标RMS为55.5957 meV，near5均值55.4086 meV（原global6均值14.4844 meV），六个新终点均出现近零N；GaS直接SCDM为48.3841 meV，near5均值8.10010 meV（原global6均值8.61826 meV），直接SCDM有近零N而near5均无。12次均未达到梯度阈值。三个原问题WF的60个局部回路整数分支均为0，S/(2pi)总范围约为−0.0691至0.0518，没有观察到±1涡旋式局部绕转；这不排除更细网格或其他回路定义下的结构。\n')
table('固定b复标量场Nnn(k,b)的相位绕数',['原种子','WF','回路序号','类型','k序号','固定b','顶点场相位','包裹相位差','相位差和rad','绕数','回路最小场模长','最大包裹相位差rad'],scalarrows)
lines.append('固定b场绕数与Wilson链接回路不同：沿同一复标量场的顶点相位差累加，能得到整数绕数，但仍依赖WF规范及有限网格采样；接近pi的相位差有离散采样歧义。完整复数场值保存在JSON。')
lines.append('\n固定b复标量场N_nn(k,b)的60个局部回路相位绕数也全部为0，未见±1；与Wilson回路的零整数分支结果一致。两者都是当前规范、16×16离散采样及所选局部回路的诊断。\n')
(DEST/'SCDM-NEAR-RESULTS.md').write_text('\n'.join(lines)+'\n')
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
dump(DEST/'scdm-near-results.json',dict(new_endpoints=results,comparisons=compare_data,loop_results=loops,scalar_field_winding=scalar,epsilon=.1,seeds=list(range(2026112101,2026112106)),old_global_seeds=reg['seeds']))
dump(DEST/'scdm-near-validation.json',dict(original_file_sha256=manifest,new_file_sha256=filehashes,training_roundtrip_max_abs_eV=roundtrip,initial_gauge_validation=initial_gauge_validation,new_endpoint_count=len(results),original_U_used_only_for_loops=True,solver_files_unchanged=True,loop_count=len(looprows),development_points=len(q)))
from openpyxl import Workbook
wb=Workbook();wb.remove(wb.active)
for i,(title,(heads,rows)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='D2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
wb.save(DEST/'scdm-near-and-loops.xlsx')
for src,dst in [('solve.jl','scdm-near-solve.jl'),('vortex.jl','scdm-near-vortex.jl'),('scalar-winding.jl','scdm-near-scalar-winding.jl'),('report.py','scdm-near-report.py')]:shutil.copy2(D/src,DEST/dst)
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
assert len(results)==12 and len(looprows)==60
print('PASS 12 new endpoints; 60 original-U loops; unchanged original endpoints/solver; gauge and Fourier validation',flush=True)
print(json.dumps(compare_data,indent=2),flush=True)
