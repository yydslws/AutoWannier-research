import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import campaign
from common import registration,short_config,target_bands
from space import limits,validate,proposal_from_config
class ProtocolTests(unittest.TestCase):
 def test_solver_failure_message_reaches_next_observation(self):
  r=dict(seed=2026111911,failed=True,failure=dict(kind='solver_error',returncode=1,message='Frozen SCDM gauge alignment is rank deficient',solver_excerpt='ERROR: Frozen SCDM gauge alignment is rank deficient'))
  e=dict(receipts=[r],aggregate=campaign.aggregate([r,r,r]),error=None)
  obs=campaign.observation(e,registration('ZrS2'),{})
  self.assertEqual(obs['failures'][0]['message'],r['failure']['message'])
  self.assertIn('rank deficient',obs['failures'][0]['solver_excerpt'])
 def test_real_failure_log_is_extracted_and_paths_are_redacted(self):
  import common
  reg=registration('ZrS2')
  def fail(command,**kw):
   kw['stdout'].write('ERROR: LoadError: Frozen SCDM constraint/orthogonality failure\n'+str(common.ROOT)+'/jobs/job_scdm_entanglement.jl\n')
   kw['stdout'].flush()
   self.assertEqual(kw['timeout'],1800)
   self.assertIn('AW_TIMING_FILE',kw['env'])
   return type('Result',(),dict(returncode=1))()
  with tempfile.TemporaryDirectory() as tmp,patch.object(common.subprocess,'run',side_effect=fail):
   r=common.long_run('ZrS2',reg['config'],Path(tmp)/'out',2026111911)
   self.assertTrue(r['failed']);self.assertEqual(r['failure']['message'],'Frozen SCDM constraint/orthogonality failure')
   self.assertNotIn(str(common.ROOT),r['failure']['solver_excerpt'])
   self.assertIn('<CODE>',r['failure']['solver_excerpt'])
 def test_failed_initializations_are_not_discarded(self):
  r=lambda x:dict(failed=False,metrics=dict(all_target=dict(RMS_meV=x),Ef_pm2=dict(RMS_meV=x)),converged=False)
  a=campaign.aggregate([r(1),r(3),dict(failed=True)])
  self.assertEqual(a['all_target_RMS_meV'],3);self.assertEqual(a['failed_slots'],1)
  self.assertIsNone(campaign.aggregate([r(1),dict(failed=True),dict(failed=True)])['all_target_RMS_meV'])
 def test_full_long_not_short_proxy(self):
  b=short_config(registration('ZrS2')['config'],10000000,600)
  self.assertEqual(b['mlwf_iterations'],10000000);self.assertEqual(b['mlwf_seconds'],600)
  with patch('common.Model') as mm:
   mm.return_value.bands.return_value=np.tile(np.arange(24),(2,1))
   c=dict(b,scdm_exclude_bands=0,scdm_frozen_prefix=4)
   np.testing.assert_array_equal(target_bands('unused',[[0,0,0]]*2,c),np.tile(np.arange(4,18),(2,1)))
 def test_random_illegal_points_are_not_repaired(self):
  b=short_config(registration('GaS')['config']);space=limits('GaS',dict(L=-13.,U=5.3,full_band_count=60));p=proposal_from_config(b,space)
  with self.assertRaises(ValueError):validate(dict(p,num_wann=999),b,space,10000000,600)
 def test_six_candidates_three_receipts_no_finalist_reselection(self):
  from contextlib import ExitStack
  reg=registration('ZrS2');base=short_config(reg['config']);n=14;ready=dict(L=-10.,U=4.,full_band_count=45,projection=[[1/45]*45 for _ in range(n)],semicore_projection=[],semicore_energy_min=[],semicore_energy_max=[])
  class Server:
   def __init__(self,*args):self.ready=ready
   def close(self):pass
  def ev(m,cfg,out):
   out.mkdir(parents=True)
   rr=[dict(seed=i,failed=False,seconds=.01,metrics=dict(all_target=dict(RMS_meV=1.),Ef_pm2=dict(RMS_meV=1.)),converged=False) for i in campaign.INIT]
   return rr,campaign.aggregate(rr)
  with tempfile.TemporaryDirectory() as tmp,ExitStack() as s:
   root=Path(tmp);here=root/'here';here.mkdir();(here/'configs').mkdir()
   for file in ['SUMMARY.md','prompt.txt','configs/registration.json']:(here/file).write_text('{}')
   sp=limits('ZrS2',ready);answer=json.dumps(dict(diagnosis='test',hypothesis='test',reason='test',config=proposal_from_config(base,sp)))
   captured=[]
   def model_request(messages,tag):
    captured.append((messages,tag));payload=json.loads(messages[1]['content'])
    self.assertNotIn('known_fixed_recipe',payload);self.assertNotIn('known_recipe_development',payload)
    self.assertEqual(payload['split'],'development');self.assertEqual(payload['search_seed'],2026111901)
    self.assertEqual(len(payload['history']),6-payload['remaining_candidates'])
    self.assertTrue(all(e['index']<len(payload['history']) for e in payload['history']))
    self.assertNotIn('previous_response_id',str(messages));return answer
   for key,val in [('BASE',root/'data'),('HERE',here),('registration',lambda m:reg),('Server',Server),('evaluate_candidate',ev),('decode',lambda *a:base),('observation',lambda *a:{}),('request',model_request)]:s.enter_context(patch.object(campaign,key,val))
   campaign.run('ZrS2',2026111901)
   self.assertEqual(len(captured),5)
   self.assertTrue(all(t.startswith('fair20261120/') for _,t in captured))
   for arm in ['B','E']:
    r=json.loads((root/'data/runs/ZrS2/2026111901'/arm/'complete.json').read_text());self.assertEqual(r['attempts'],6);self.assertEqual(len(r['events']),6);self.assertEqual(r['winner']['index'],0)
    self.assertTrue(all(len(e['receipts'])==3 for e in r['events']))
if __name__=='__main__':unittest.main()
