import unittest
import numpy as np
from metrics import compare
class CommonTargetTests(unittest.TestCase):
 def test_far_band_error_is_not_hidden_by_near_fermi_mask(self):
  ref=np.array([[-8.,-.5,.5,8.],[-7.,-.3,.6,7.]])
  pred=ref+np.array([.1,.001,.001,.1])
  r=compare(ref,pred,0.)
  self.assertAlmostEqual(r['Ef_pm2']['RMS_meV'],1.)
  self.assertGreater(r['all_target']['RMS_meV'],70.)
  self.assertEqual(len(r['per_band_RMS_meV']),4)
 def test_no_silent_band_dropping_or_nan(self):
  with self.assertRaises(ValueError):compare(np.zeros((2,3)),np.zeros((2,2)),0.)
  with self.assertRaises(ValueError):compare(np.zeros((2,2)),np.full((2,2),np.nan),0.)
if __name__=='__main__':unittest.main()
