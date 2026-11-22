"""Pre-run numerical protocol checks and failure-slot/fallback integration test."""
from common import *
from prepare import candidates,SEVEN
import tempfile
import unittest
from unittest.mock import patch
import importlib.util
spec=importlib.util.spec_from_file_location("structured_run",HERE/"run.py")
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)

class Protocol(unittest.TestCase):
 def test_frozen_candidates_and_training_capacity(self):
  for i,m in enumerate(MATERIALS):
   r=verify_inputs(m);n=r['config']['common_target_count']
   with np.load(BASE/'metadata'/m/'spectra.npz') as d:en=d['training_full'];actual=candidates(r,r['baseline']['config'],en,i)
   self.assertEqual(actual,r['candidates']);self.assertEqual(len(actual['G']),12);self.assertEqual(len(actual['J']),12)
   for p in actual['G']:
    c=p['config'];self.assertEqual(c['scdm_column_pool'],r['configs']['B']['scdm_column_pool'])
    self.assertAlmostEqual(c['scdm_frozen_bounds'][0]+r['physical_Ef'],r['L']-.1)
    if not p['error']:
     lo,hi=np.array(c['scdm_frozen_bounds'])+r['physical_Ef'];self.assertLessEqual(int(((en>=lo)&(en<=hi)).sum(axis=1).max()),c['num_wann'])
   baseline=set(r['baseline']['config']['scdm_column_pool'])
   for p in actual['J']:
    self.assertFalse(p['error']);changed=baseline.symmetric_difference(p['config']['scdm_column_pool']);self.assertEqual(changed,set(r['shells'][p['toggled_shell']]))
    self.assertGreaterEqual(len(p['config']['scdm_column_pool']),p['config']['num_wann'])
 def test_only_seven_lower_changed(self):
  for m,r in load(HERE/'registration.json')['seven'].items():
   new=load(Path(r['folder'])/'registration.json');old=load(Path(r['source'])/'registration.json')
   self.assertEqual(len(new['jobs']),3)
   for k,j in new['jobs'].items():
    a=old['jobs'][k]['config'];b=j['config'];self.assertEqual([f for f in b if b[f]!=a[f]],['scdm_frozen_bounds']);self.assertEqual(b['scdm_frozen_bounds'][1],2.)
 def test_failed_candidates_count_and_baseline_fallback(self):
  m='hBN';r=registration(m);calls=[]
  class Fake:
   def __init__(self,*a):self.process=self
   def poll(self):return None
   def close(self):pass
  def failed(m,cfg,path,seed,server):
   calls.append(path);return dict(failed=True,seed=seed,converged=False)
  with tempfile.TemporaryDirectory() as td,patch.object(run,'BASE',Path(td)),patch.object(run,'Server',Fake),patch.object(run,'run_evaluation',failed):
   w=run.search(m,'G');saved=load(Path(td)/'search'/m/'G/complete.json')
   self.assertEqual(len(calls),12);self.assertEqual(saved['attempts'],12);self.assertEqual(w['index'],-1);self.assertEqual(w['config'],r['baseline']['config'])
if __name__=='__main__':unittest.main()
