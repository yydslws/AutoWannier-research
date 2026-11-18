import importlib.util
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('final_evaluation',ROOT/'tools/final/evaluate.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class FinalEvaluationTests(unittest.TestCase):
 def test_gradient_categories_use_both_stages(self):
  cfg=dict(mlwf_g_tol=1e-6,disentangle_tol=1e-7)
  def category(g,s):return m.convergence(dict(gradient_inf=g,SMV=dict(projector_residual=s)),cfg)['category']
  self.assertEqual(category(1e-6,1e-7),'梯度达到阈值')
  self.assertEqual(category(2e-6,1e-7),'在10倍阈值内')
  self.assertEqual(category(1e-6,1.01e-6),'仅函数值停止变化或到上限')
  self.assertEqual(m.convergence(dict(gradient_inf=0),{})['category'],'未知')
 def test_empty_window_is_missing_not_zero(self):
  self.assertEqual(m.stats(np.array([1.,2.]),np.array([False,False]))['RMS_meV'],None)
 def test_eta_common_zero_shift_and_reference_error(self):
  ref=np.array([[-2.,0.,3.]]);pred=ref+np.array([[.001,.002,.5]])
  expected=m.eta(ref,pred,2.)
  self.assertAlmostEqual(expected,m.eta(ref-5,pred-5,-3.),places=10)
  self.assertGreater(m.eta(ref,pred,4.),expected*10)
if __name__=='__main__':unittest.main()
