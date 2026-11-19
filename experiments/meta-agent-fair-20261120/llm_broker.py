"""Shared-file queue: compute nodes never receive or copy API credentials.

The login-host broker reads the existing Codex config for each request. Queue
files contain only the exact model input and a returned text/error envelope.
"""
import json,os,sys,time,uuid
from common import BASE,dump
from llm_api import BudgetStop
QUEUE=BASE/'api-queue'
def atomic(path,obj):
 tmp=path.with_suffix('.tmp');dump(tmp,obj);os.replace(tmp,path)
def request(messages,tag,max_output=8192):
 if (BASE/'API-STOP.json').exists():raise BudgetStop('Global API stop is active')
 if not (QUEUE/'heartbeat.json').exists():raise RuntimeError('API broker is not running')
 QUEUE.mkdir(parents=True,exist_ok=True);id=uuid.uuid4().hex;req=QUEUE/(id+'.request.json');res=QUEUE/(id+'.response.json')
 atomic(req,dict(messages=messages,tag=tag,max_output=max_output,created=time.time()));start=time.monotonic()
 while time.monotonic()-start<1800:
  if res.exists():
   r=json.loads(res.read_text())
   if r['status']=='budget_stop':raise BudgetStop(r['error'])
   if r['status']!='ok':raise RuntimeError(r['error'])
   return r['answer']
  if (BASE/'API-STOP.json').exists():atomic(QUEUE/(id+'.cancel.json'),dict(reason='budget stop'));raise BudgetStop('Global API stop is active')
  if time.time()-json.loads((QUEUE/'heartbeat.json').read_text())['time']>300:raise RuntimeError('API broker heartbeat expired')
  time.sleep(1)
 atomic(QUEUE/(id+'.cancel.json'),dict(reason='Client timeout'));raise RuntimeError('API broker response timeout')
def serve():
 import fcntl
 from llm_api import call
 QUEUE.mkdir(parents=True,exist_ok=True)
 with (QUEUE/'broker.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('Broker already active')
  atomic(QUEUE/'heartbeat.json',dict(time=time.time()))
  import threading
  heartbeat_stop=threading.Event()
  def heartbeat():
   while not heartbeat_stop.wait(5):atomic(QUEUE/'heartbeat.json',dict(time=time.time()))
  threading.Thread(target=heartbeat,daemon=True).start()
  start=time.monotonic();dump(QUEUE/'broker.json',dict(pid=os.getpid(),start=time.time()))
  while time.monotonic()-start<24*3600 and not (QUEUE/'shutdown.json').exists():
   for req in sorted(QUEUE.glob('*.request.json'),key=lambda p:p.stat().st_mtime):
    id=req.name.split('.')[0];res=QUEUE/(id+'.response.json')
    if res.exists():continue
    if (QUEUE/(id+'.cancel.json')).exists():atomic(res,dict(status='cancelled',error='Client cancelled before API call'));continue
    r=json.loads(req.read_text())
    try:answer=call(r['messages'],r['tag'],r['max_output']);reply=dict(status='ok',answer=answer)
    except BudgetStop as e:
     reply=dict(status='budget_stop',error=str(e));atomic(BASE/'API-STOP.json',dict(reason=str(e)))
    except Exception as e:reply=dict(status='error',error=str(e))
    atomic(res,reply)
   time.sleep(1)
if __name__=='__main__':serve()
