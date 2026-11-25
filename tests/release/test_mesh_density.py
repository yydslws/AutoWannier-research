"""Fourier boundary mass, Nyquist weights and energy-zero invariance."""
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.evaluation import Model
from tools.mesh_density import boundary


class MeshBoundaryTest(unittest.TestCase):
    def model(self,mesh,shift=0.):
        k=np.array(list(itertools.product(np.arange(mesh)/mesh,np.arange(mesh)/mesh,[0.])))
        h=(shift+3+2*np.cos(2*np.pi*k[:,0])+4*np.cos(2*np.pi*(mesh//2)*k[:,0]))[:,None,None]
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp)/'H_k_wann.h5','w') as f:f['H_k_wann']=h
            m=Model(tmp,mesh=mesh)
        return m,k,h

    def test_mesh_interpolation_at_training_points(self):
        for mesh in (16,20,24):
            model,k,h=self.model(mesh)
            np.testing.assert_allclose(model.bands(k),h[:,:,0],atol=2e-12)

    def test_nyquist_mass_and_energy_zero(self):
        model,_,_=self.model(16)
        proxy=boundary(model)
        # Fourier coefficients: onsite=3, ±1=1, Nyquist=4.
        self.assertAlmostEqual(proxy['outer1_all_fraction'],16/(9+2+16))
        self.assertAlmostEqual(proxy['outer1_offsite_fraction'],16/(2+16))
        shifted,_,_=self.model(16,shift=100.)
        self.assertAlmostEqual(boundary(shifted)['outer2_offsite_fraction'],proxy['outer2_offsite_fraction'])
        self.assertLess(boundary(shifted)['outer1_all_fraction'],proxy['outer1_all_fraction'])


if __name__=='__main__':unittest.main()
