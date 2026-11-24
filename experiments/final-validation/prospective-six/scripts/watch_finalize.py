"""Wait for all preregistered paired arms, then audit/freeze/once-score."""
import json,subprocess,sys,time,datetime
from pathlib import Path
b=Path(__file__).resolve().parent
materials=['WS2','PtS2','ZrTe2','NbSe2','InS','GaN']
started=time.monotonic()
while True:
 done=[m for m in materials if (b/'runs'/m/'complete.json').exists()]
 counts={m:{arm:len(list((b/'runs'/m/arm/'confirmation').glob('*/*/receipt.json'))) for arm in ['scan','none']} for m in materials if m not in done}
 print(datetime.datetime.now().isoformat(timespec='seconds'),'complete',done,'pending confirmations',counts,flush=True)
 if len(done)==6:break
 if time.monotonic()-started>4*3600:raise TimeoutError('Not all six paired arms complete')
 time.sleep(45)
for phase in ['audit','freeze','score','report']:
 print('FINALIZATION',phase,flush=True)
 subprocess.run([sys.executable,str(b/'finalize.py'),phase],cwd=b,check=True)
print('ALL SIX FINALIZED',flush=True)
