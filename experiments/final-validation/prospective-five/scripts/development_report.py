"""Report completed development arms only. Never generate or read holdout points."""
from pathlib import Path
import json,csv
B=Path(__file__).resolve().parent
MATS=['BP','SiC','AlN','InTe','TiS2']
load=lambda p:json.loads(p.read_text())
rows=[];pending=[]
for m in MATS:
 p=B/'runs'/m/'complete.json'
 if not p.exists():pending.append(m);continue
 x=load(p);rows.append(x)
lines=['# 五材料开发集进度','','仅开发集；留出点未生成。待完成：'+', '.join(pending),'','|材料|投影均值|预测|不扫RMS meV|扫描RMS meV|判对错|','|---|---:|---|---:|---:|---|']
for x in rows:
 lines.append(f"|{x['material']}|{x['highest_band_mean']:.9f}|{x['prediction']}|{x['development_no_scan_RMS_meV']}|{x['development_scan_RMS_meV']}|{x['rule_correct']}|")
(B/'DEVELOPMENT.md').write_text('\n'.join(lines)+'\n')
(B/'development-progress.json').write_text(json.dumps({'completed':rows,'pending':pending,'holdout_generated':(B/'holdout').exists(),'SiC_structure_pending':(B/'structure-decision-pending.json').exists()},indent=2)+'\n')
assert not (B/'holdout').exists(), 'Development report must precede holdout'
print('\n'.join(lines))
