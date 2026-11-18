import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import evaluation as e
import numpy as np
class EvaluationTest(unittest.TestCase):
 def test_metrics(self):
  ref=np.array([[-1.,0.,1.]])
  self.assertAlmostEqual(e.band_errors(ref,ref+.001,2)['eta_meV'],1)
  self.assertAlmostEqual(e.band_errors(ref,ref+.001,2)['eta2_meV'],1)
 def test_curvature_cartesian_units(self):
  class Parabola:
   def bands(self,k):return np.array([[7.619964231073853*np.dot(x,x)/2] for x in k])
  c=e.curvature(Parabola(),0,[0.,0.,0.],np.eye(3))
  np.testing.assert_allclose(c['0.0025']['signed_mass_m_e'],[1.,1.])
 def test_truncation_unreachable(self):
  r=np.array([[0,0,0]]);h=np.ones((1,1,1))
  self.assertTrue(e.truncation_cost(r,h,[[0,0,0]],[[1]])['reachable'])
  self.assertIsNone(e.truncation_cost(r,h,[[0,0,0]],[[2]])['cost'])
 def test_physical_shell_and_actual_pruning(self):
  r=np.array([[-1,0,0],[0,0,0],[1,0,0]]);h=np.array([[[1e-7]],[[1.]],[[1e-7]]])
  result=e.truncation_cost(r,h,[[0,0,0]],[[1.]],lattice=2*np.eye(3))
  self.assertEqual(result['curve'][-1]['radius'],2)
  self.assertEqual(result['curve'][-1]['elements'],1)
  self.assertEqual(result['cost'],1)
if __name__=='__main__':unittest.main()
