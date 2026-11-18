import unittest
import numpy as np
import scipy.linalg as la
from overlap_scan import inverse_half,matrix
from window_error_floor import forced_interval_error

class OverlapDiagnosticTests(unittest.TestCase):
    def test_metric_whitening_singular_values_are_gauge_invariant(self):
        si=np.array([[2.,.3],[.3,1.]])+0j;sj=np.array([[1.,.1j],[-.1j,3.]])
        ai,_,_=inverse_half(si);aj,_,_=inverse_half(sj)
        m=np.array([[1.,.2j],[.5,2.]])
        q=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)
        self.assertTrue(np.allclose(la.svdvals(ai@m@aj),la.svdvals((ai@q).conj().T@m@(aj@q))))
    def test_midpoint_reverse_is_adjoint_left_generally_is_not(self):
        si=np.diag([1.,2.]);sj=np.diag([2.,3.]);sm=(si+sj)/2
        phase=[np.exp(-1j*np.array([.2,.7])*f) for f in (2*np.pi,1,.5)]
        for mode,expected in [('midpoint',True),('left_correct_units',False),('original_left_2pi',False)]:
            f=matrix(mode,si,sj,sm,phase)
            b=matrix(mode,sj,si,sm,[p.conj() for p in phase])
            self.assertEqual(np.allclose(f,b.conj().T),expected)
    def test_frozen_high_band_forces_error_independent_of_optimizer(self):
        e=np.array([0.,1.,2.,3.])
        error,_,_=forced_interval_error(e,[1,2,3,4],[4],0,2)
        self.assertTrue(np.array_equal(error,[0.,2.]))
        error,_,_=forced_interval_error(e,[1,2],[1,2],0,2)
        self.assertTrue(np.array_equal(error,[0.,0.]))
    def test_excluding_target_from_active_window_forces_error(self):
        e=np.array([0.,1.,2.,3.])
        error,_,_=forced_interval_error(e,[1,2],[],1,2)
        self.assertTrue(np.array_equal(error,[1.,1.]))
        with self.assertRaises(ValueError):forced_interval_error(e,[1],[2],0,2)

if __name__=='__main__':unittest.main()
