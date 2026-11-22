"""Protocol tests use no paid requests or scientific search evaluations."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from common import *
from space import validate,sample
import llm_api

class Protocol(unittest.TestCase):
 def test_baselines_and_fixed_solver(self):
  for m in MATERIALS:
   r=registration(m)
   for a,c in r['configs'].items():
    p=proposal(c,r);v=validate(p,r)
    self.assertEqual(v['spread_form'],'log');self.assertEqual(v['scdm_entanglement'],'erfc')
    self.assertEqual(v['scdm_exclude_bands'],c['common_target_offset'])
    self.assertEqual(v['num_wann'],c['num_wann']);self.assertEqual(v['scdm_column_pool'],c['scdm_column_pool'])
    self.assertAlmostEqual(c['fermi_level']+c['scdm_frozen_bounds'][0],r['L']-.1)
 def test_disallow_other_controls(self):
  r=registration('hBN');p=proposal(r['config'],r)
  for key,value in [('spread_form','standard'),('exclude_bands',0),('weight_function','gaussian')]:
   with self.assertRaises(ValueError):validate(dict(p,**{key:value}),r)
  for key,value in [('extra',99),('sigma',0),('mu',float('nan')),('removed_shells',['invented'])]:
   with self.assertRaises(ValueError):validate(dict(p,**{key:value}),r)
 def test_random_space(self):
  for m in MATERIALS:
   r=registration(m);rng=np.random.default_rng(77)
   for _ in range(100):
    p,draws=sample(r,rng);self.assertGreaterEqual(draws,1);validate(p,r)
 def test_no_paid_request_past_cap(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(llm_api,'BASE',Path(tmp)),patch.object(llm_api,'credentials',return_value=('https://invalid.example/v1','test-secret')),patch.object(llm_api,'rate_snapshot',return_value=dict(input_per_million=2.8,output_per_million=14.)):
   dump(Path(tmp)/'api/ledger.json',dict(calls=[],charged_upper_usd=38.99))
   with patch.object(llm_api.urllib.request,'urlopen') as network:
    with self.assertRaises(llm_api.BudgetStop):llm_api.call([dict(role='user',content='x'*5000)],'test')
    network.assert_not_called()
 def test_api_is_exact_requested_model(self):
  self.assertEqual(llm_api.MODEL,'gpt-6.1-sol');self.assertEqual(llm_api.CAP_USD,40.);self.assertEqual(llm_api.MAX_CALLS,60)
 def test_captured_responses_request_and_fee_settlement(self):
  rates=dict(input_per_million=2.8,output_per_million=14.,group_upper=1.,model=dict(model_ratio=1.4,completion_ratio=5.,cache_ratio=.1))
  captured=[]
  class Response:
   headers={}
   def __init__(self,x):self.obj=x
   def __enter__(self):return self
   def __exit__(self,*args):pass
   def read(self):return json.dumps(self.obj).encode()
  def urlopen(req,**kw):
   if req.full_url.endswith('/responses'):
    body=json.loads(req.data);captured.append(body)
    return Response(dict(model='gpt-6.1-sol',status='completed',id='mock',usage=dict(input_tokens=8,output_tokens=5),output=[dict(type='message',content=[dict(type='output_text',text='{}')])]))
   return Response(dict(data=[]))
  with tempfile.TemporaryDirectory() as tmp,patch.object(llm_api,'BASE',Path(tmp)),patch.object(llm_api,'credentials',return_value=('https://invalid.example/v1','test-secret')),patch.object(llm_api,'rate_snapshot',return_value=rates),patch.object(llm_api.urllib.request,'urlopen',side_effect=urlopen):
   self.assertEqual(llm_api.call([dict(role='user',content='test')],'mock'),'{}')
   self.assertEqual(captured[0]['reasoning'],dict(effort='medium'));self.assertFalse(captured[0]['store'])
   self.assertEqual(set(captured[0]),{'model','reasoning','input','max_output_tokens','store'})
   ledger=load(Path(tmp)/'api/ledger.json');self.assertAlmostEqual(ledger['charged_upper_usd'],(8*2.8+5*14)/1e6)
 def test_registration_protocol_and_blind_hashes(self):
  r=load(HERE/'registration.json')
  self.assertEqual(sha(HERE/'README.md'),r['protocol_sha256']);self.assertEqual(sha(HERE/'prompt.txt'),r['prompt_sha256'])
  self.assertEqual(sha(HERE/'blind-kpoints.json'),r['blind']['sha256'])

if __name__=='__main__':unittest.main()
