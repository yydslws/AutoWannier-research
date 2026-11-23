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

    def test_reproduction_allows_schema_cleanup_but_rejects_numerical_changes(self):
        import json
        import tempfile
        from pathlib import Path
        from workflow.selection import digest
        from tools.compare_reproduction import compare
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old_rows=[];new_rows=[]
            for index in range(14):
                for name,rows,config in [('old',old_rows,{'scdm_mu':1.,'window_search':'random'}),
                                         ('new',new_rows,{'scdm_mu':1.})]:
                    output=root/name/str(index);output.mkdir(parents=True)
                    (output/'config.json').write_text(json.dumps(config))
                    rows.append(dict(label=str(index),failed=False,output=str(output),config_sha256=digest(config)))
            selected={'all_target':dict(failed=True,candidate_id=None)}
            previous=root/'previous.json';fresh=root/'fresh.json'
            previous.write_text(json.dumps(dict(search=old_rows,selected=selected)))
            fresh.write_text(json.dumps(dict(screen=new_rows,selected=selected)))
            self.assertEqual(compare(fresh,previous),[])
            changed={'scdm_mu':2.};output=Path(new_rows[0]['output'])
            (output/'config.json').write_text(json.dumps(changed))
            new_rows[0]['config_sha256']=digest(changed)
            fresh.write_text(json.dumps(dict(screen=new_rows,selected=selected)))
            with self.assertRaisesRegex(ValueError,'effective config changed'):
                compare(fresh,previous)
