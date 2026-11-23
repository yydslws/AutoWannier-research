import unittest
import numpy as np
from workflow.targets import resolve_target, orbital_indices


class Targets(unittest.TestCase):
    def setUp(self):
        self.e = np.tile([-5., -1., 1., 3., 7.], (256, 1))
        self.w = np.eye(5)

    def resolve(self, target):
        return resolve_target({'target': target}, self.e, self.w, [42], [[2]], 1.)

    def test_offset_and_energy_reference(self):
        self.assertEqual(self.resolve({'offset': 1, 'count': 2}), (1, 2))
        self.assertEqual(self.resolve({'energy': [-2, 0]}), (1, 2))
        self.assertEqual(self.resolve({'energy': [-1, 1], 'reference': 'absolute'}), (1, 2))
        with self.assertRaises(ValueError): self.resolve({'energy': [20, 30]})
        with self.assertRaises(ValueError): self.resolve({'offset': True, 'count': 2})

    def test_complete_shells_and_radial_indices(self):
        self.assertEqual(orbital_indices('Mo:d, Se:p', [42,34,34], [[0,2,2],[0,1],[0,1]]),
                         list(range(1,6))+list(range(12,15))+list(range(16,19)))
        self.assertEqual(orbital_indices('Mo:d2', [42], [[2,2]]), list(range(5,10)))
        with self.assertRaises(ValueError): orbital_indices('Mo:f', [42], [[2]])

    def test_orbital_interval_uses_training_projection(self):
        e=np.zeros((256,8)); w=np.zeros((5,8)); w[:,2:7]=np.eye(5)
        self.assertEqual(resolve_target({'target': {'orbitals': 'Mo:d'}}, e,w,[42],[[2]],0.), (2,5))
        with self.assertRaises(ValueError):
            resolve_target({'target': {'offset':0,'count':1},'target_count':1},e,w,[42],[[2]],0.)

    def test_internal_valence_target_clips_freezing_but_legacy_keeps_gap_check(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from workflow import prepare as module
        class AO:
            spinful=False
            ef=0.
            types=[[0,0,0]]
            def bands(self,q):return np.tile([-2.,-1.,0.],(len(q),1))
        energies=np.tile([[-2.,-1.,0.],[0.,1.,2.]],(128,1))
        with TemporaryDirectory() as folder:
            pre=Path(folder);(pre/'element.dat').write_text('42\n')
            with patch.object(module,'AO',return_value=AO()),patch.object(module,'training',return_value=(energies,np.eye(3))):
                cs,_,ref,info=module.prepare({'target':{'energy':[1.5,2.5],'reference':'absolute'}},pre,np.zeros((224,3)))
                self.assertEqual((info['target_offset'],info['target_count']),(2,1))
                self.assertEqual(ref.shape,(224,1))
                self.assertEqual(cs[2]['capacity_steps'],0)
                self.assertEqual(cs[2]['config']['scdm_frozen_bounds'],[-.1,3.6])
                self.assertTrue(all(c['config']['scdm_frozen_clip_to_manifold'] for c in cs))
                with self.assertRaisesRegex(ValueError,'global semicore'):
                    module.prepare({'target_offset':2,'target_count':1},pre,np.zeros((224,3)))
