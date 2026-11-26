"""Synthetic-only once guard, shared prediction cache and unequal target slices."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from workflow.selection import dump,load
from tools.final_hybrid_validation import score
class HybridTests(unittest.TestCase):
 def test_score_once_shared_model_and_common_target(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp);calls={'ao':0,'model':0}
   for folder,offset,count,mesh in [('new',1,3,24),('old',0,3,16)]:
    dump(out/folder/'config.json',dict(common_target_offset=offset,common_target_count=count,kmesh=[mesh,mesh,1],num_wann=count))
   new=dict(output=str(out/'new'),Omega=1.,converged=False,seed=None);old=dict(output=str(out/'old'),Omega=2.,converged=True,seed=1)
   dump(out/'registration.json',dict(seed=37,materials=dict(fake=dict(inputs='fake',development_points=[[0,0,0]]))))
   dump(out/'freeze.json',dict(files={},materials=dict(fake=dict(selected=dict(development=new,omega=new,baseline=old)))))
   class FakeAO:
    def __init__(self,p):pass
    def bands(self,q):calls['ao']+=1;return np.tile(np.arange(5.),(len(q),1))
    ef=1.
   class FakeModel:
    def __init__(self,p,mesh):self.o=1 if mesh==24 else 0
    def bands(self,q):calls['model']+=1;return np.tile(np.arange(self.o,self.o+3.),(len(q),1))+.001
   with patch('tools.final_hybrid_validation.AO',FakeAO),patch('tools.final_hybrid_validation.Model',FakeModel):score(out)
   self.assertEqual(calls,dict(ao=1,model=2));r=load(out/'holdout/results.json')['materials']['fake'];self.assertEqual(r['common_offset'],1);self.assertEqual(r['common_count'],2)
   self.assertAlmostEqual(r['development']['common']['all_target']['RMS_meV'],1.)
   with self.assertRaises(FileExistsError):score(out)
   self.assertEqual(calls,dict(ao=1,model=2))
if __name__=='__main__':unittest.main()
