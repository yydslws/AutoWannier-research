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

    def test_auto_minimal_valence_basis_derivation_and_spinful(self):
        from workflow.targets import minimal_valence_orbitals, orbital_indices, resolve_target
        # p-block + p-block (hBN)
        self.assertEqual(minimal_valence_orbitals([5, 7], [[0,0,1,1,2], [0,0,1,1,2]]), 'B:s,B:p,N:s,N:p')
        # d-block + p-block (MoTe2)
        self.assertEqual(minimal_valence_orbitals([42, 52, 52], [[0,0,0,1,1,2], [0,0,0,1,1,2,2], [0,0,0,1,1,2,2]]), 'Mo:d,Te:s,Te:p')
        # 3D Si / GaAs
        self.assertEqual(minimal_valence_orbitals([14, 14], [[0,0,1,1,2], [0,0,1,1,2]]), 'Si:s,Si:p')
        self.assertEqual(minimal_valence_orbitals([31, 33], [[0,0,1,1,2], [0,0,1,1,2]]), 'Ga:s,Ga:p,As:s,As:p')
        # Spinful orbital_indices maps per-atom [up, down]
        ids = orbital_indices('B:s,N:p', [5, 7], [[0,1], [0,1]], spinful=True)
        # Atom 0 (B): spatial 4 (0:s, 1..3:p) -> spinful up 0..3, down 4..7; B:s -> [0, 4]
        # Atom 1 (N): spatial 4 -> spinful up 8..11, down 12..15; N:p -> [9,10,11, 13,14,15]
        self.assertEqual(ids, [0, 4, 9, 10, 11, 13, 14, 15])
        # Omitted target or target={auto: true} resolves automatically
        en = np.tile(np.arange(8, dtype=float), (4, 1))
        w = np.eye(8)
        self.assertEqual(resolve_target({}, en, w, [5, 7], [[0,1], [0,1]], 0.0), (0, 8))
        self.assertEqual(resolve_target({'target': {'auto': True}}, en, w, [5, 7], [[0,1], [0,1]], 0.0), (0, 8))


    def test_auto_semicore_filter_and_pure_d_metal(self):
        from workflow.targets import minimal_valence_orbitals
        # CaO: Ca:s1 is semicore (-30 eV), O:s1 (-17 eV) and O:p1 (-2 eV) are valence -> O:s,O:p
        # AO layout: Ca [s1, s2, p1] (5 orbs), O [s1, p1] (4 orbs) => 9 orbs, 9 bands
        en = np.array([[-30., -20., -20., -20., -17., -3., -2., -1., +8.]])
        w = np.eye(9)
        spec_cao = minimal_valence_orbitals([20, 8], [[0, 0, 1], [0, 1]], energies=en, weights=w, ef=0.0)
        self.assertEqual(spec_cao, 'O:s,O:p')
        # Pure d-block metal W: W:s1 (valence 6s), W:p1 (semicore 5p), W:d1 (5d) -> W:s,W:d
        en_w = np.array([[-25., -25., -25., -4., -2., -1., 0., 1., 2.]])
        w_w = np.zeros((9, 9))
        w_w[0, 8] = 1.0          # W:s1 at +2 eV (non-semicore)
        w_w[1:4, 0:3] = np.eye(3) # W:p1 at -25 eV (semicore)
        w_w[4:9, 3:8] = np.eye(5) # W:d1 at -4..+1 eV
        self.assertEqual(minimal_valence_orbitals([74], [[0, 1, 2]], energies=en_w, weights=w_w, ef=0.0), 'W:s,W:d')
        # Pure d-block intermetallic with semicore Sc:s1 -> Sc:s2,Sc:d,Ag:s,Ag:d
        en_agsc = np.array([[-35., -2., -1., 0., 1., 2., 3., -3., -2., -1., 0., 1., 2.]])
        w_agsc = np.eye(13)
        self.assertEqual(
            minimal_valence_orbitals([21, 47], [[0, 0, 2], [0, 2]], energies=en_agsc, weights=w_agsc, ef=0.0),
            'Sc:s2,Sc:d,Ag:s,Ag:d'
        )
        # Elemental alkali metal Na (s1 semicore, s2 valence) falls back to Na:s2
        en_na = np.array([[-40., -1.]])
        w_na = np.eye(2)
        self.assertEqual(minimal_valence_orbitals([11], [[0, 0]], energies=en_na, weights=w_na, ef=0.0), 'Na:s2')
