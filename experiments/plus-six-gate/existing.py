"""Training objective only: never load error labels to select A or B."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2];D=Path(__file__).resolve().parent
source=ROOT/'experiments/spread-form-formal';results=json.loads((source/'results.json').read_text());reg=json.loads((source/'registration.json').read_text());rows=[];perseed=[]
for m in ['ZrS2','GaS','MoTe2','MoS2','SnSe2']:
 rr=[r for r in results['rows'] if r['mesh']==16 and r['form']=='log' and r['material']==m]
 arms={arm:sorted([r for r in rr if r['arm']==arm],key=lambda r:r['seed']) for arm in ['A','B']};n=next(j['config']['num_wann'] for j in reg['jobs'].values() if j['mesh']==16 and j['form']=='log' and j['arm']=='A' and j['material']==m)
 def calc(a,b):
  if not a:return dict(selection=None,reason='A missing endpoint',delta_per_extra=None,base_per_wf=None,ratio=None,threshold=None)
  av=sum(a)/len(a);base=av/n
  if not b:return dict(selection='A',reason='B construction failed',delta_per_extra=None,base_per_wf=base,ratio=None,threshold=3*base)
  bv=sum(b)/len(b);delta=(bv-av)/6
  return dict(selection='B' if base>0 and delta<=3*base else 'A',reason='inequality passed' if base>0 and delta<=3*base else 'inequality failed',delta_per_extra=delta,base_per_wf=base,ratio=delta/base if base>0 else None,threshold=3*base)
 vals={arm:[r['Omega_log'] for r in v if not r['failed']] for arm,v in arms.items()}
 main=calc(vals['A'] if len(vals['A'])==3 else [],vals['B'] if len(vals['B'])==3 else [])
 rows.append(dict(material=m,nw_A=n,Omega_A_each=vals['A'],Omega_B_each=vals['B'],Omega_A_standard_each=[r['Omega'] for r in arms['A'] if not r['failed']],Omega_B_standard_each=[r['Omega'] for r in arms['B'] if not r['failed']],Omega_A_mean=sum(vals['A'])/3 if len(vals['A'])==3 else None,Omega_B_mean=sum(vals['B'])/3 if len(vals['B'])==3 else None,**main))
 for a,b in zip(arms['A'],arms['B']):perseed.append(dict(material=m,seed=a['seed'],nw_A=n,Omega_A_log=None if a['failed'] else a['Omega_log'],Omega_B_log=None if b['failed'] else b['Omega_log'],**calc([] if a['failed'] else [a['Omega_log']],[] if b['failed'] else [b['Omega_log']])))
out=dict(source_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in ['results.json','registration.json']},Omega_form='log',rows=rows,per_seed=perseed)
(D/'existing-ratios.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
fmt=lambda x:'—' if x is None else f'{x:.10g}' if isinstance(x,float) else str(x)
lines=['# 已有五材料：log / 16×16无标签比值','','r=[(Ω_B−Ω_A)/6]/(Ω_A/nw_A)，r≤3且B构造成功选B。材料主判据使用三个固定种子平均log Ω；不读取误差来选择。B失败时比值为空。','','|材料|nw_A|平均Ω_A|平均Ω_B|d=(B−A)/6|a=Ω_A/nw_A|r=d/a|3a|选择|','|'+'|'.join(['---']*9)+'|']
for r in rows:lines.append('|'+ '|'.join(fmt(r[k]) for k in ['material','nw_A','Omega_A_mean','Omega_B_mean','delta_per_extra','base_per_wf','ratio','threshold','selection'])+'|')
lines+=['','## 三种子原始Ω与逐种子判据','','|材料|种子|log Ω_A|log Ω_B|r|选择|','|'+'|'.join(['---']*6)+'|']
for r in perseed:lines.append('|'+ '|'.join(fmt(r[k]) for k in ['material','seed','Omega_A_log','Omega_B_log','ratio','selection'])+'|')
(D/'EXISTING.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:12]))

from openpyxl import Workbook
wb=Workbook();ws=wb.active;ws.title='材料判据';keys=['material','nw_A','Omega_A_mean','Omega_B_mean','delta_per_extra','base_per_wf','ratio','threshold','selection','reason'];ws.append(keys)
for r in rows:ws.append([r[k] for k in keys])
ws=wb.create_sheet('逐种子');keys=['material','seed','nw_A','Omega_A_log','Omega_B_log','delta_per_extra','base_per_wf','ratio','threshold','selection','reason'];ws.append(keys)
for r in perseed:ws.append([r[k] for k in keys])
ws=wb.create_sheet('原standardΩ仅供核对');ws.append(['材料','A三个种子Ω_standard','B三个种子Ω_standard'])
for r in rows:ws.append([r['material'],json.dumps(r['Omega_A_standard_each']),json.dumps(r['Omega_B_standard_each'])])
for ws in wb:
 ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=25
wb.save(D/'existing-ratios.xlsx')
