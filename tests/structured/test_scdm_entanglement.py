import unittest
from autowannier import stages_for
from methods.switches import normalize

class ScdmSwitchTests(unittest.TestCase):
    def test_opt_in_and_defaults(self):
        stages,c=stages_for(dict(methods={'scdm_entanglement':True},num_wann=3,scdm_mu=0.,scdm_sigma=1.))
        self.assertEqual(stages,['scdm_entanglement'])
        self.assertFalse(c['use_MLWF'])
        self.assertFalse(normalize({})[1])
    def test_rank_completion_is_explicit_boolean_and_scdm_scoped(self):
        key='scdm_frozen_allow_rank_deficient_alignment'
        base=dict(methods={'scdm_entanglement':True},scdm_mu=0.,scdm_sigma=1.)
        self.assertFalse(normalize(base)[0].get(key,False))
        self.assertTrue(normalize(dict(base,**{key:True}))[0][key])
        self.assertNotIn(key,normalize({key:True})[0])
        for bad in [1,'true',None]:
            with self.assertRaises(ValueError):normalize(dict(base,**{key:bad}))
    def test_incompatible_and_invalid(self):
        base=dict(methods={'scdm_entanglement':True},scdm_mu=0.,scdm_sigma=1.)
        for change in ({'scdm_sigma':0},{'scdm_mu':float('nan')},{'scdm_basis':'unknown'},
                       {'methods':{'scdm_entanglement':True,'auto_window':True}}):
            with self.assertRaises(ValueError): normalize(dict(base,**change))
    def test_mixture_passes_public_normalization_and_checks_coefficient(self):
        base=dict(methods={'scdm_entanglement':True},scdm_mu=0.,scdm_sigma=1.,scdm_entanglement='mixture')
        for mix in [0.,.35,1.]:
            c,active=normalize(dict(base,scdm_weight_mix=mix))
            self.assertTrue(active)
            self.assertEqual(c['scdm_entanglement'],'mixture')
            self.assertEqual(c['scdm_weight_mix'],mix)
        for mix in [-.1,1.1,float('nan'),'0.5',True]:
            with self.assertRaises(ValueError):normalize(dict(base,scdm_weight_mix=mix))

class ScdmSeedTests(unittest.TestCase):
    def test_seed_requires_explicit_source_and_smv(self):
        c=dict(methods={'auto_window':True,'scdm_seed_smv':True},scdm_seed_ao_path='/model/W_AO.h5',scdm_seed_ao_sha256='abc')
        stages,normalized=stages_for(c)
        self.assertEqual(stages,['disentangle'])
        self.assertEqual(normalized['scdm_seed_ao_path'],c['scdm_seed_ao_path'])
        with self.assertRaises(ValueError):normalize(dict(methods={'scdm_seed_smv':True}))
        with self.assertRaises(ValueError):normalize(dict(methods={'auto_window':True,'scdm_seed_smv':True}))
