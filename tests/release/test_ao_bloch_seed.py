import unittest
import numpy as np
from tools.ao_bloch_seed import grid,real_space,bloch
class BlochSeedTest(unittest.TestCase):
    def test_nonconstant_complex_AO_coefficients_and_phase(self):
        rng=np.random.default_rng(42);a=rng.normal(size=(5,3))+1j*rng.normal(size=(5,3));b=rng.normal(size=(5,3))+1j*rng.normal(size=(5,3))
        for n in [15,16]:
            q=grid(n);w=a[None]+np.exp(2j*np.pi*(q[:,0]-2*q[:,1]))[:,None,None]*b
            r,wr=real_space(w,n)
            np.testing.assert_allclose(bloch(r,wr,q),w,atol=1e-12)
            q2=grid(24);expected=a[None]+np.exp(2j*np.pi*(q2[:,0]-2*q2[:,1]))[:,None,None]*b
            np.testing.assert_allclose(bloch(r,wr,q2),expected,atol=1e-12)
    def test_even_nyquist_split(self):
        q=grid(16);w=np.exp(2j*np.pi*8*q[:,0])[:,None,None];r,wr=real_space(w,16);q2=grid(22)
        np.testing.assert_allclose(bloch(r,wr,q2)[:,0,0],np.cos(2*np.pi*8*q2[:,0]),atol=1e-12)
if __name__=='__main__':unittest.main()
