import unittest
from autowannier import stages_for
from methods.switches import normalize

class ScdmSwitchTests(unittest.TestCase):
    def test_opt_in_and_defaults(self):
        stages,c=stages_for(dict(methods={'scdm_entanglement':True},num_wann=3,scdm_mu=0.,scdm_sigma=1.))
        self.assertEqual(stages,['scdm_entanglement'])
        self.assertFalse(c['use_MLWF'])
        self.assertFalse(normalize({})[1])
    def test_incompatible_and_invalid(self):
        base=dict(methods={'scdm_entanglement':True},scdm_mu=0.,scdm_sigma=1.)
        for change in ({'scdm_sigma':0},{'scdm_mu':float('nan')},{'scdm_basis':'unknown'},
                       {'methods':{'scdm_entanglement':True,'auto_window':True}}):
            with self.assertRaises(ValueError): normalize(dict(base,**change))
