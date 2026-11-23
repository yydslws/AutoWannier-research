import unittest
from workflow.configuration import active_config, preset


class Configuration(unittest.TestCase):
    def test_archival_preset_drops_retired_stages_without_mutation(self):
        old={'num_wann':2,'scdm_mu':1.,'scdm_sigma':.2,'scdm_column_pool':[1,2],
             'baseline':'fixed','disentangle_iterations':10,'window_search':'random',
             'init_gauge':'single','mlwf_restarts':0,'target_orbitals':[1,2]}
        clean=active_config(old)
        self.assertEqual(set(clean),{'num_wann','scdm_mu','scdm_sigma','scdm_column_pool','init_gauge'})
        self.assertEqual(preset({'A':old},'reference'),clean)
        self.assertEqual(preset({'reference':clean},'reference'),clean)
        clean['scdm_column_pool'].append(3)
        self.assertEqual(old['scdm_column_pool'],[1,2])
        with self.assertRaises(ValueError):preset({'reference':{},'A':{}},'reference')
