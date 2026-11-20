from pathlib import Path
import json,sys,hashlib,shutil,itertools
import numpy as np
D=Path(__file__).resolve().parent;S=D.parent/'multistart-omega-dev-20261120';N=D.parent/'scdm-near-gauge-dev-20261120';ROOT=S/'code';REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/multistart-omega'
reg=json.loads((S/'registration.json').read_text());manifest=json.loads((D/'source-manifest.json').read_text())
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
import h5py
old_audits={(r['material'],r['seed']):r for r in json.loads((DEST/'diagonal-results.json').read_text())['original_endpoints']}
qfile=ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json';q=np.array(json.loads(qfile.read_text()));assert len(q)==224
kinds=['all_target','Ef_pm2','outside_Ef_pm2'];names=['direct']+[f'global-{s}' for s in range(2026112001,2026112007)]
results={};baselines={};stage_rows=[];paired_rows=[];summary_rows=[];error_rows=[];band_rows=[];hashes={};roundtrips={};gaugechecks={}
for m in ['ZrS2','GaS']:
 meta=reg['materials'][m];cfg=dict(meta['grids']['16']['B']);cfg.pop('mlwf_initial_global_seed',None)
 for fn,h in meta['input_sha256'].items():assert hashlib.sha256((Path(meta['inputs'])/fn).read_bytes()).hexdigest()==h
 ao=AO(meta['inputs']);o=cfg['common_target_offset'];n=cfg['common_target_count'];ref=ao.bands(q)[:,o:o+n]
 for name in names:
  seed=0 if name=='direct' else int(name.split('-')[1])
  if name=='direct':
   old=json.loads((N/'runs'/m/'direct/report.json').read_text());oldmetrics=json.loads((DEST/'scdm-near-results.json').read_text())['new_endpoints'][m+'/direct']['metrics'];a=old['final'];oldgrad=old['gradient'];oldseconds=old['MLWF_seconds']
  else:
   old=json.loads((S/'runs'/f'{m}-B16'/str(seed)/'receipt.json').read_text());oldmetrics=old['metrics'];a=old_audits[(m,seed)];oldgrad=old['gradient'];oldseconds=old['MLWF_seconds']
  baselines[f'{m}/{name}']=dict(Omega=a['Omega'],min_N=a['global_min_abs_Nnn'],small_N_count=a['total_count_below_1e_minus6'],gradient=oldgrad,metrics=oldmetrics,seconds=oldseconds)
 for arm in ['wannierjl','log']:
  for name in names:
   out=D/'runs'/arm/m/name;r=json.loads((out/'report.json').read_text());key=f'{arm}/{m}/{name}';base=baselines[f'{m}/{name}'];results[key]=r
   assert json.loads((out/'config.json').read_text())==cfg
   assert r['scdm']['selected']['columns']==reg['jobs'][m+'-B16']['expected_columns'];assert np.allclose(r['scdm']['anchor_point'],reg['jobs'][m+'-B16']['expected_anchor'])
   assert abs(r['validation']['objective_replacement_residual'])<1e-8 and min(x['absolute_error'] for x in r['validation']['finite_differences'])<1e-7
   with h5py.File(out/'initial-gauge.h5') as f:Q=read_complex(f['Q']).T
   pairedpath=D.parent/'two-stage-od-dev-20261121/runs'/m/name/'initial-gauge.h5'
   with h5py.File(pairedpath) as f:pairedQ=read_complex(f['Q']).T
   gaugeerr=float(np.linalg.norm(Q-pairedQ));assert gaugeerr<1e-14
   gaugechecks[key]=gaugeerr
   for p in out.iterdir():
    if p.is_file():hashes[str(p.relative_to(D))]=hashlib.sha256(p.read_bytes()).hexdigest()
   if r['failed']:error_rows.append([arm,m,name,base['Omega'],base['min_N']]+[base['metrics'][k]['RMS_meV'] for k in kinds]+[r['error'].splitlines()[0]])
   stages=[]
   if 'log_end' in r:stages.append(('log_end','对数600s结束','log-end-',r['log_seconds'],r['log_stop'],r['log_constraints']))
   if 'final' in r:stages.append(('final','LBFGS原Ω600s' if arm=='wannierjl' else '原Ω追加300s结束','',r['seconds'],r['stop'],r['constraints']))
   r['stage_metrics']={}
   for stage,label,prefix,seconds,stop,constraints in stages:
    assert constraints['subspace_change']<1e-8 and constraints['frozen_projector_error']<1e-8
    a=r[stage];assert a['orthonormality_error']<1e-8
    model=Model(out,mesh=16,filename=prefix+'H_k_wann.h5');metric=metrics(ref,model.bands(q)[:,:n],ao.ef);r['stage_metrics'][stage]=metric
    ks=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
    with h5py.File(out/(prefix+'H_k_wann.h5')) as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
    delta=float(np.max(abs(model.bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
    assert delta<1e-9;roundtrips[key+'/'+stage]=delta
    stage_rows.append([arm,m,name,label,a['Omega'],a['Omega_log'],a['full_gradient'],a['log_gradient'],a['global_min_abs_Nnn'],a['total_count_below_1e_minus6']]+[metric[k]['RMS_meV'] for k in kinds]+[seconds,stop,'是' if a['full_gradient']<=1e-6 else '否'])
    paired_rows.append([arm,m,name,label,base['Omega'],a['Omega'],a['Omega']-base['Omega'],base['min_N'],a['global_min_abs_Nnn'],base['small_N_count'],a['total_count_below_1e_minus6'],base['gradient'],a['full_gradient']]+[base['metrics'][k]['RMS_meV'] for k in kinds]+[metric[k]['RMS_meV'] for k in kinds]+[metric['all_target']['RMS_meV']-base['metrics']['all_target']['RMS_meV']])
    band_rows.append([arm,m,name,label]+metric['per_band_RMS_meV'])
  for stage in (['final'] if arm=='wannierjl' else ['log_end','final']):
   for cohort,ids in [('direct',['direct']),('global6',names[1:])]:
    rr=[(name,results[f'{arm}/{m}/{name}']) for name in ids if stage in results[f'{arm}/{m}/{name}'].get('stage_metrics',{})]
    if rr:
     summary_rows.append([arm,m,stage,cohort,len(rr),len(ids),float(np.mean([baselines[f'{m}/{name}']['Omega'] for name,r in rr])),float(np.mean([r[stage]['Omega'] for name,r in rr])),float(np.mean([baselines[f'{m}/{name}']['metrics']['all_target']['RMS_meV'] for name,r in rr])),float(np.mean([r['stage_metrics'][stage]['all_target']['RMS_meV'] for name,r in rr])),sum(baselines[f'{m}/{name}']['small_N_count']>0 for name,r in rr),sum(r[stage]['total_count_below_1e_minus6']>0 for name,r in rr),sum(r[stage]['full_gradient']<=1e-6 for name,r in rr),sum(r['stage_metrics'][stage]['all_target']['RMS_meV']<baselines[f'{m}/{name}']['metrics']['all_target']['RMS_meV'] for name,r in rr)])
lines=['# Wannier.jl后端与对数离散对照','','仅用开发集；[规则与目标定义](BACKEND-LOG-SUMMARY.md)。两组各14次配对起点。表中完整Ω和完整梯度均按原native定义核算，Ω_log和log梯度按实验定义核算；不将优化器停止条件当作实际梯度收敛。对数阶段后与再接原Ω300秒后都给出误差。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.10g}'
 return str(x).replace('|','&#124;')
def table(title,heads,rows):
 tables[title]=(heads,rows);lines.extend(['','## '+title,'','| '+' | '.join(map(fmt,heads))+' |','|'+'|'.join(['---']*len(heads))+'|']);lines.extend('| '+' | '.join(map(fmt,row))+' |' for row in rows)
table('各阶段终点和三项误差',['组','材料','起点','阶段','原Ω Å²','Ω_log','原Ω投影梯度','log投影梯度','最小|Nnn|','<1e-6个数','全目标RMS meV','Ef±2 RMS meV','其余RMS meV','实际秒数','停止原因','原梯度收敛'],stage_rows)
table('与原单段逐种子配对',['组','材料','起点','阶段','原单段Ω','新原Ω','ΔΩ','原最小|Nnn|','新最小|Nnn|','原近零数','新近零数','原单段梯度','新原梯度','原全目标RMS','原Ef±2 RMS','原其余RMS','新全目标RMS','新Ef±2 RMS','新其余RMS','全目标ΔRMS'],paired_rows)
table('直接SCDM与六随机起点的描述汇总',['组','材料','阶段','起点组','可用数','预定数','可用配对原Ω均值','可用新原Ω均值','可用配对原RMS均值','可用新RMS均值','原近零终点数','新近零终点数','新终点原Ω梯度收敛数','误差降低次数'],summary_rows)
if error_rows:table('失败记录（没有可报告的新终点）',['组','材料','起点','原单段Ω','原单段最小|Nnn|','原单段全目标RMS meV','原单段Ef±2 RMS','原单段其余RMS','错误首行'],error_rows)
for arm in ['wannierjl','log']:
 for m in ['ZrS2','GaS']:
  cfg=reg['materials'][m]['grids']['16']['B'];n=cfg['common_target_count'];o=cfg['common_target_offset']
  for start in range(0,n,8):table(f'{arm}-{m}逐带{start+1}–{min(n,start+8)}',['组','材料','起点','阶段']+[f'T{i+1}/AO{o+i+1} RMS meV' for i in range(start,min(n,start+8))],[r[:4]+r[4+start:4+min(n,start+8)] for r in band_rows if r[0]==arm and r[1]==m])
lines.extend(['','wannierjl组为现有后端整体变化，包括LBFGS、梯度、线搜索及Stiefel_SVD回缩。log组先600秒对数目标再300秒原目标，与原600秒对照总预算不等。所有结果均保留，未筛选未收敛终点；失败不补跑不同配置。'])
lines.append('\n结果口径：Wannier.jl返回8/14个终点，5个ZrS2随机起点和GaS直接SCDM共6次触发其|N_nn|<1e-10硬检查，没有可报告的新终点。ZrS2随机组可用1/6，因此其成功子样本均值不代表六次总体表现。对数阶段14次均无近零记录；接回原Ω后ZrS2为1/7、GaS为0/7有近零记录。ZrS2六随机全目标RMS均值原单段14.4844、对数结束1.93371、接原Ω后2.98191 meV；GaS为8.61826、8.93237、8.51508 meV。所有返回终点按原Ω梯度口径均未达1e-6。此批对数形式能避免其阶段终点近零，但切回原Ω仍可能重现；换用现有Wannier.jl后端也未普遍消除近零问题。\n')
(DEST/'BACKEND-LOG-RESULTS.md').write_text('\n'.join(lines)+'\n')
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
dump(DEST/'backend-log-results.json',dict(endpoints=results,baselines=baselines,summary=summary_rows,failures=error_rows))
dump(DEST/'backend-log-validation.json',dict(original_source_sha256=manifest,new_source_sha256=hashes,training_roundtrip_max_abs_eV=roundtrips,paired_gauge_fro_errors=gaugechecks,original_files_unchanged=True,solver_files_unchanged=True,setup_failure_count=28,setup_failure_reason='Julia scope error before optimizer; archived, no scientific parameter changes',preflight={m:json.loads((D/f'{m}-log-preflight.json').read_text()) for m in ['ZrS2','GaS']},run_count=len(results),validated_stage_count=len(roundtrips),development_points=len(q)))
from openpyxl import Workbook
wb=Workbook();wb.remove(wb.active)
for i,(title,(heads,rows)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='E2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
wb.save(DEST/'backend-log.xlsx')
for src,dst in [('solve.jl','backend-log-solve.jl'),('log-objective.jl','backend-log-objective.jl'),('report.py','backend-log-report.py'),('launch.py','backend-log-launch.py')]:shutil.copy2(D/src,DEST/dst)
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
assert len(results)==28
print('PASS 28 runs;',len(roundtrips),'validated stages;',len(error_rows),'failures; unchanged source/solver files',flush=True)
print(json.dumps(summary_rows,indent=2),flush=True)
