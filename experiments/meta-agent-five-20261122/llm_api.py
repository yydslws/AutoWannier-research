"""Responses client with credential-free full transcripts and a locked dollar ledger.

Conservative charge ignores cache discounts. Unknown-usage calls retain their
worst-case reservation. One lock covers reserve -> request -> settle across jobs.
"""
import fcntl,json,os,pathlib,time,tomllib,urllib.request,urllib.error
from contextlib import contextmanager
from common import dump
BASE=pathlib.Path(os.environ["AW_DATA"])/"meta-agent-five-20261122"
MODEL='gpt-6.1-sol';STOP_USD=39.;CAP_USD=40.;MAX_CALLS=60
class BudgetStop(RuntimeError):pass
def credentials():
 home=pathlib.Path(os.environ.get('CODEX_HOME',str(pathlib.Path.home()/'.codex')))
 cfg=tomllib.loads((home/'config.toml').read_text());p=cfg['model_providers'][cfg['model_provider']]
 if cfg.get('model')!=MODEL or p.get('wire_api')!='responses':raise ValueError('Current provider/model differs from registered Responses configuration')
 key=os.environ.get(p.get('env_key','OPENAI_API_KEY'))
 if not key:key=json.loads((home/'auth.json').read_text()).get('OPENAI_API_KEY')
 if not key:raise ValueError('No existing API credential available')
 return p['base_url'].rstrip('/'),key
@contextmanager
def locked():
 p=BASE/'api';p.mkdir(parents=True,exist_ok=True)
 with (p/'ledger.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  yield p

def rate_snapshot(base):
 url=base.removesuffix('/v1')+'/api/pricing'
 with urllib.request.urlopen(url,timeout=30) as r:pricing=json.load(r)
 model=next(x for x in pricing['data'] if x['model_name']==MODEL)
 if model['quota_type']!=0:raise BudgetStop('Unsupported price type')
 # New API model_ratio=1 means 1 quota/input token, 500000 quota/USD.
 with urllib.request.urlopen(base.removesuffix('/v1')+'/api/status',timeout=30) as r:status=json.load(r)['data']
 if status.get('quota_per_unit')!=500000 or status.get('usd_exchange_rate')!=1:raise BudgetStop('Billing conversion changed')
 # Recent authenticated token logs show effective group_ratio=1; public ratios
 # can be lower. Use at least one and disregard cache discounts, conservatively.
 group=max([1.]+[float(x) for x in pricing['group_ratio'].values()])
 # Only groups allowing this model matter; global maximum is a safer bound.
 return dict(source=url,model=model,group_upper=group,quota_per_usd=500000,input_per_million=2*model['model_ratio']*group,output_per_million=2*model['model_ratio']*model['completion_ratio']*group)

def call(messages,tag,max_output=8192):
 base,key=credentials()
 body=dict(model=MODEL,reasoning=dict(effort='medium'),input=messages,max_output_tokens=max_output,store=False)
 wire=json.dumps(body,ensure_ascii=False).encode()
 with locked() as p:
  ledger=json.loads((p/'ledger.json').read_text()) if (p/'ledger.json').exists() else dict(calls=[],charged_upper_usd=0.,stop_usd=STOP_USD,cap_usd=CAP_USD)
  try:rates=rate_snapshot(base)
  except Exception:raise BudgetStop('Cannot verify live gateway pricing; no model request sent') from None
  # One UTF-8 byte per input token is a conservative bound; extra 4096 tokens
  # cover protocol framing. Refuse inputs above the registered request cap.
  if len(wire)>100000:raise BudgetStop('Request exceeds registered 100kB input limit')
  reserve=((len(wire)+4096)*rates['input_per_million']+max_output*rates['output_per_million'])/1e6
  if len(ledger['calls'])>=MAX_CALLS or ledger['charged_upper_usd']+reserve>=STOP_USD:
   dump(p/'STOP.json',dict(reason='Approaching API limit',charged_upper_usd=ledger['charged_upper_usd'],next_reservation=reserve,calls=len(ledger['calls']),stop_usd=STOP_USD));raise BudgetStop('API stopped before $39 conservative ledger threshold / 60 call limit')
  i=len(ledger['calls']);dest=p/f'{i:04d}';dest.mkdir(exist_ok=False);dump(dest/'request.json',body);dump(dest/'pricing.json',rates)
  row=dict(index=i,tag=tag,started_epoch=time.time(),reserved_usd=reserve,charged_upper_usd=reserve,status='inflight',usage=None)
  ledger['calls'].append(row);ledger['charged_upper_usd']+=reserve;dump(p/'ledger.json',ledger);start=time.monotonic()
  obj=None
  try:
   req=urllib.request.Request(base+'/responses',data=wire,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=240) as r:raw=r.read().decode();request_id=r.headers.get('x-request-id')
   # Server-returned content is stored fully, with a defensive credential scrub.
   raw=raw.replace(key,'[REDACTED_CREDENTIAL]');(dest/'response.json').write_text(raw+'\n');obj=json.loads(raw)
   row.update(status=obj.get('status','unknown'),response_id=obj.get('id'),request_id=request_id,model=obj.get('model'))
   usage=obj.get('usage');row['usage']=usage
   if usage and type(usage.get('input_tokens')) is int and type(usage.get('output_tokens')) is int and usage['input_tokens']>=0 and usage['output_tokens']>=0:
    charge=(usage['input_tokens']*rates['input_per_million']+usage['output_tokens']*rates['output_per_million'])/1e6
    # Do not reduce the reservation if reported consumption violates its bound.
    row['charged_upper_usd']=max(charge,reserve) if charge>reserve else charge
    row['estimated_cache_adjusted_usd']=(max(0,usage['input_tokens']-usage.get('input_tokens_details',{}).get('cached_tokens',0))*.000002*rates['model']['model_ratio']+usage.get('input_tokens_details',{}).get('cached_tokens',0)*.000002*rates['model']['model_ratio']*rates['model'].get('cache_ratio',1)+usage['output_tokens']*.000002*rates['model']['model_ratio']*rates['model']['completion_ratio'])*rates['group_upper']
   if usage and (usage.get('input_tokens',0)>len(wire)+4096 or usage.get('output_tokens',0)>max_output):
    dump(p/'STOP.json',dict(reason='Gateway usage exceeded registered request bound'));raise BudgetStop('Gateway usage exceeded request bound')
   if obj.get('model')!=MODEL:raise ValueError('Gateway returned unexpected model')
   if obj.get('status')!='completed':raise ValueError('Response not completed; full response retained')
   answer=''.join(part.get('text','') for item in obj.get('output',[]) if item.get('type')=='message' for part in item.get('content',[]) if part.get('type')=='output_text')
   if not answer:raise ValueError('No output text')
   return answer
  except BudgetStop:
   row.update(status='budget_stop');raise
  except urllib.error.HTTPError as e:
   raw=e.read().decode(errors='replace').replace(key,'[REDACTED_CREDENTIAL]');(dest/'error-response.txt').write_text(raw);row.update(status='http_error',http_code=e.code);raise RuntimeError('Gateway HTTP '+str(e.code)+'; response saved without credentials') from None
  except Exception as e:
   row.update(status='error',error_type=type(e).__name__)
   raise RuntimeError('API '+type(e).__name__+'; inspect saved response/ledger') from None
  finally:
   row['seconds']=time.monotonic()-start
   if row.get('usage'):
    try:
     req=urllib.request.Request(base.removesuffix('/v1')+'/api/log/token',headers={'Authorization':'Bearer '+key})
     with urllib.request.urlopen(req,timeout=15) as resp:logs=json.load(resp).get('data',[])
     matches=[x for x in logs if x.get('type')==2 and x.get('model_name')==MODEL and x.get('prompt_tokens')==row['usage']['input_tokens'] and x.get('completion_tokens')==row['usage']['output_tokens'] and row['started_epoch']-5<=x.get('created_at',0)<=time.time()+5]
     exact=[x for x in matches if x.get('request_id') and x.get('request_id') in [row.get('request_id'),row.get('response_id')]]
     matched=exact if len(exact)==1 else matches
     if len(matched)==1:
      x=matched[0];row['billed_usd']=x['quota']/500000;row['billing_match']='request_id' if len(exact)==1 else 'unique_model_token_counts_time_window'
      dump(dest/'billing.json',{k:x.get(k) for k in ['quota','prompt_tokens','completion_tokens','model_name','created_at','group']})
    except Exception:row['billing_lookup']='unavailable; upper estimate retained'
   ledger['charged_upper_usd']=sum(x['charged_upper_usd'] for x in ledger['calls']);dump(p/'ledger.json',ledger)
