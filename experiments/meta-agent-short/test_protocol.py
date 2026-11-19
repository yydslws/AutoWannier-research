import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from policy import RuleAgent
from campaign import config
class ProtocolTests(unittest.TestCase):
 def test_blind_rejected(self):
  with self.assertRaises(ValueError):RuleAgent().propose({'split':'development','holdout_score':1},[],[],{'seconds':1,'evaluations':1})
 def test_baseline_and_projection_order(self):
  actions=[dict(id='baseline',num_wann=2,pool=[1,2]),dict(id='drop-strong',num_wann=2,pool=[2]),dict(id='drop-weak',num_wann=2,pool=[1])]
  obs=dict(split='development',projection=[[.99,.01],[.99,.01]],per_band_error2=[1,1])
  agent=RuleAgent();budget=dict(seconds=1,evaluations=1)
  self.assertEqual(agent.propose(obs,actions,[],budget).action_id,'baseline')
  self.assertEqual(agent.propose(obs,actions,[dict(action_id='baseline')],budget).action_id,'drop-weak')
 def test_config_changes_real_pool_and_bounds(self):
  c=config({},dict(num_wann=3,pool=[1,3,5]),[2,.1,-3,1])
  self.assertEqual(c['scdm_column_pool'],[1,3,5]);self.assertEqual(c['scdm_frozen_bounds'],[-3.,1.]);self.assertEqual(c['num_wann'],3);self.assertTrue(c['use_MLWF']);self.assertEqual(c['mlwf_iterations'],40);self.assertEqual(c['mlwf_seconds'],15.)
if __name__=='__main__':unittest.main()
