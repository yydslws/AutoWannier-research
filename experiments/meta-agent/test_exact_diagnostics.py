import unittest
import numpy as np
from evaluate_exact_reference import one_step

class ExactDiagnosticTests(unittest.TestCase):
    def test_one_step_residual_is_gauge_invariant_and_detects_subspace_change(self):
        e=[np.arange(15,dtype=float)]
        u=np.eye(15,dtype=complex)[:,:14]
        windows=dict(outer=[-1.,20.],frozen_upper_eV=10.,capacity_removed_1based=[[]])
        self.assertLess(one_step([u],e,[[(0,np.eye(15))]],[1.],windows),1e-12)
        q,_=np.linalg.qr(np.random.default_rng(7).normal(size=(14,14)))
        self.assertLess(one_step([u@q],e,[[(0,np.eye(15))]],[1.],windows),1e-12)
        # A changed cross-overlap tilts one free state toward the omitted band.
        cross=np.eye(15,dtype=complex);cross[14,11]=2.
        self.assertGreater(one_step([u],e,[[(0,cross)]],[1.],windows),1.)

if __name__=='__main__':unittest.main()
