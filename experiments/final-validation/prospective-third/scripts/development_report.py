"""Read completed development records only; no holdout access or point generation."""
from pathlib import Path
import json
B=Path(__file__).resolve().parent;MATS=['HfTe2','TiSe2','TaS2','PtTe2']
rows=[];pending=[]
for m in MATS:
 p=B/'runs'/m/'complete.json'
 if not p.exists():pending.append(m);continue
 rows.append(json.loads(p.read_text()))
lines=['# 第三批开发进度','','|材料|不扫目标RMS meV|扫描目标RMS meV|规则1|规则2|','|---|---:|---:|---|---|']
for r in rows:lines.append(f"|{r['material']}|{r['development_no_scan_RMS_meV']}|{r['development_scan_RMS_meV']}|{r['rule_verdicts']['rule1']}|{r['rule_verdicts']['rule2']}|")
lines+=['','待完成：'+(', '.join(pending) or '无')]
(B/'DEVELOPMENT.md').write_text('\n'.join(lines)+'\n');(B/'development-progress.json').write_text(json.dumps(dict(completed=rows,pending=pending),indent=2)+'\n');print('\n'.join(lines))
