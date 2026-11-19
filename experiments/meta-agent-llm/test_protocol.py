import json,tempfile,unittest,urllib.error
from pathlib import Path
from unittest.mock import patch
import numpy as np
from common import registration,short_config,target_bands
from space import limits,validate,proposal_from_config,encode,decode
import llm_api
class SpaceTests(unittest.TestCase):
 def setUp(self):
  self.r=registration('ZrS2');self.b=short_config(self.r['config']);self.space=limits('ZrS2',dict(L=-9.,U=4.,full_band_count=45));self.p=proposal_from_config(self.b,self.space)
 def test_shared_space_roundtrip(self):
  c=decode(encode(self.b,self.space),self.b,self.space,120,45)
  for k in ['num_wann','scdm_exclude_bands','scdm_column_pool','scdm_entanglement']:self.assertEqual(c[k],self.b[k])
  self.assertAlmostEqual(c['scdm_mu'],self.b['scdm_mu'])
 def test_semicore_requires_capacity_and_sets_fixed_prefix(self):
  p=dict(self.p,exclude_bands=0)
  with self.assertRaises(ValueError):validate(p,self.b,self.space,40,15)
  p['num_wann']=18;c=validate(p,self.b,self.space,40,15)
  self.assertEqual(c['scdm_frozen_prefix'],4)
  self.assertEqual(c['semicore_min_bands'],0)
 def test_illegal_actions_not_clipped(self):
  for update in [dict(num_wann=100),dict(sigma=0),dict(mu=float('nan')),dict(shells=['invented']),dict(exclude_bands=2),dict(weight_mix=-.1),dict(frozen_bounds=[1,-1])]:
   with self.subTest(update=update),self.assertRaises(ValueError):validate(dict(self.p,**update),self.b,self.space,40,15)
 def test_fixed_semicore_slice_not_best_matching(self):
  c=dict(self.b,scdm_exclude_bands=0,scdm_frozen_prefix=4,num_wann=18)
  fake=np.tile(np.arange(18),(2,1))
  with patch('common.Model') as model:
   model.return_value.bands.return_value=fake
   np.testing.assert_array_equal(target_bands('unused',[[0,0,0],[.1,0,0]],c),fake[:,4:18])
  with self.assertRaises(ValueError):target_bands('unused',[],dict(c,scdm_frozen_prefix=0))
class FakeResponse:
 def __init__(self,obj):self.raw=json.dumps(obj).encode();self.headers={}
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def read(self):return self.raw
class ApiTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.p=Path(self.temp.name)
  for name,val in [('BASE',self.p),('credentials',lambda:('https://example.invalid/v1','dummy-secret')),('rate_snapshot',lambda base:dict(input_per_million=2.,output_per_million=10.,group_upper=1.,model=dict(model_ratio=1,completion_ratio=5,cache_ratio=.1)))]:
   p=patch.object(llm_api,name,val);p.start();self.addCleanup(p.stop)
 def response(self,usage=True):
  x=dict(id='r',model=llm_api.MODEL,status='completed',output=[dict(type='message',content=[dict(type='output_text',text='{"ok":true}')])])
  if usage:x['usage']=dict(input_tokens=10,output_tokens=5,input_tokens_details=dict(cached_tokens=0))
  return FakeResponse(x)
 def ledger(self):return json.loads((self.p/'api/ledger.json').read_text())
 def test_full_transcripts_and_usage_settlement(self):
  with patch('urllib.request.urlopen',return_value=self.response()):a=llm_api.call([dict(role='user',content='diagnose')],'test',128)
  self.assertEqual(a,'{"ok":true}');l=self.ledger();self.assertAlmostEqual(l['charged_upper_usd'],.00007)
  for f in (self.p/'api').rglob('*'):
   if f.is_file():self.assertNotIn('dummy-secret',f.read_text())
  self.assertTrue((self.p/'api/0000/request.json').exists());self.assertTrue((self.p/'api/0000/response.json').exists())
 def test_unknown_usage_keeps_reservation(self):
  with patch('urllib.request.urlopen',return_value=self.response(False)):llm_api.call([dict(role='user',content='diagnose')],'test',128)
  r=self.ledger()['calls'][0];self.assertEqual(r['charged_upper_usd'],r['reserved_usd']);self.assertIsNone(r['usage'])
 def test_near_limit_stops_before_request(self):
  (self.p/'api').mkdir();(self.p/'api/ledger.json').write_text(json.dumps(dict(calls=[dict(charged_upper_usd=44.999)],charged_upper_usd=44.999)))
  with patch('urllib.request.urlopen') as network,self.assertRaises(llm_api.BudgetStop):llm_api.call([dict(role='user',content='diagnose')],'test',8192)
  network.assert_not_called();self.assertTrue((self.p/'api/STOP.json').exists())
 def test_failed_network_call_keeps_cost_reservation(self):
  with patch('urllib.request.urlopen',side_effect=urllib.error.URLError('network')),self.assertRaises(RuntimeError):llm_api.call([dict(role='user',content='diagnose')],'test',128)
  r=self.ledger()['calls'][0];self.assertEqual(r['charged_upper_usd'],r['reserved_usd']);self.assertEqual(r['status'],'error')

class CampaignTests(unittest.TestCase):
 def test_five_arms_finish_with_same_objective_and_complete_receipts(self):
  import campaign
  from contextlib import ExitStack
  reg=registration('ZrS2');base=short_config(reg['config']);n=14;nao=45
  ready=dict(L=-9.,U=4.,full_band_count=nao,projection=[[1/nao]*nao for _ in range(n)],semicore_projection=[],training_energies=[])
  space=limits('ZrS2',ready);proposal=proposal_from_config(base,space)
  report=dict(Omega=1.,orthonormality_error=0.,final_frozen_projector_error=0.,subspace_change_after_MLWF=0.,scdm=dict(frozen=[dict(frozen_count=2,gauge_min_singular=.1)]),MLWF_converged=False,MLWF_iterations_actual=40,MLWF_seconds=.01)
  met=dict(all_target=dict(RMS_meV=1.,max_meV=2.),Ef_pm2=dict(RMS_meV=1.,max_meV=2.),outside_Ef_pm2=dict(RMS_meV=1.,max_meV=2.),per_band_RMS_meV=[1.]*n)
  class Solver:
   def __init__(self,*a):self.ready=ready;self.p=type('P',(),dict(poll=lambda self:None))()
   def invoke(self,*a):return dict(success=True,report=report)
   def close(self):pass
  with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
   root=Path(tmp);here=root/'experiment';(here/'configs').mkdir(parents=True)
   (here/'configs/protocol.json').write_text(json.dumps(dict(short_steps=40,short_seconds=15)))
   for name in ['SUMMARY.md','prompt.txt']:(here/name).write_text('test')
   (here/'configs/registration.json').write_text('{}')
   for name,val in [('BASE',root/'data'),('HERE',here),('Server',Solver),('development',lambda m:(reg,np.zeros((2,3)),np.zeros((2,n)))),('evaluate',lambda *a:met),('call',lambda *a:json.dumps(dict(diagnosis='test',hypothesis='test',reason='test',config=proposal))),('long_run',lambda m,c,d,i:dict(seed=i,failed=False,seconds=.01,metrics=met,converged=False))]:stack.enter_context(patch.object(campaign,name,val))
   campaign.run('ZrS2',2026111901)
   out=root/'data/runs/ZrS2/2026111901'
   for arm,count in [('A',1),('A+',13),('B',24),('D',24),('E',24)]:
    r=json.loads((out/arm/'complete.json').read_text());self.assertEqual(r['attempts'],count);self.assertEqual(len(r['repeats']),3);self.assertFalse(r['budget_exceeded']);self.assertIsNotNone(r['winner'])
   events=json.loads((out/'E/search-progress.json').read_text())['events'];self.assertEqual(len(events),24)
   self.assertTrue(all(e['config']['mlwf_iterations']==40 for e in events))

if __name__=='__main__':unittest.main()
