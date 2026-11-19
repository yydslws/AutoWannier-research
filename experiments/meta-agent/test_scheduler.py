"""Scheduler contract with a fake expensive solver: actual policies/ledger/configs."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
import numpy as np
from search import run
from prepare import SEEDS,ROOT,digest

class SchedulerTests(unittest.TestCase):
    def test_all_arms_count_candidates_and_preserve_three_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs=Path(tmp)/'meta-agent/inputs/ZrS2';inputs.mkdir(parents=True)
            (inputs/'input-receipt.json').write_text('{}')
            calls=[]
            def fake_invoke(config,inputs,out,timeout):
                self.assertGreater(timeout,0)
                self.assertTrue(config['window_search_defer_test'])
                calls.append((dict(config),out))
                return dict(returncode=0,seconds=1.,evaluations=config.get('window_search_evaluations',1),
                    invalid_candidates=0,solver_failures=0,report=dict(best_theta=[2.,12.,.01]),output=str(out))
            metric=dict(all_target=dict(RMS_meV=10.),Ef_pm2=dict(RMS_meV=1.),
                per_band_error2_meV2=[100.]*14,gradient=1e-6,smv_residual=1e-7)
            ao=Mock();ao.bands.return_value=np.zeros((224,18))
            catalog=json.loads((ROOT/'experiments/meta-agent/configs/ZrS2-catalog.json').read_text())
            def fake_digest(p):
                return catalog['input_sha256'][p.name] if p.parent==inputs else digest(p)
            with patch.dict(os.environ,AW_DATA=tmp,AW_META_ROOT=str(Path(tmp)/'meta-agent')),patch('search.AO',return_value=ao),\
                 patch('search.invoke',side_effect=fake_invoke),patch('search.development',return_value=metric),\
                 patch('search.digest',side_effect=fake_digest):
                for arm in 'ABCD':run('ZrS2',arm,2026111901,600)
            for arm in 'ABCD':
                root=Path(tmp)/'meta-agent/formal/ZrS2/2026111901'/arm
                ledger=json.loads((root/'ledger.json').read_text())
                self.assertEqual(ledger['evaluations'],24)
                final=json.loads((root/'finalists.json').read_text())
                self.assertFalse(final['blind_opened'])
                self.assertEqual([r['initialization_seed'] for r in final['repeats']],list(SEEDS))
                self.assertEqual(final['winner']['config']['window_parameters'],[2.,12.,.01])
                if arm in 'CD':self.assertEqual(len({s['action_id'] for s in final['stages']}),3)
            repeat_calls=[c for c,p in calls if p.name.startswith('repeat-')]
            self.assertEqual(len(repeat_calls),12)
            self.assertTrue(all(c['window_search']=='default' and c['use_MLWF'] and c['mlwf_seconds']==600 for c in repeat_calls))
            search_calls=[c for c,p in calls if p.name.startswith('stage-')]
            self.assertTrue(all(not c['use_MLWF'] for c in search_calls))
            self.assertTrue(all(json.loads((Path(tmp)/'meta-agent/formal/ZrS2/2026111901'/arm/'ledger.json').read_text())['limit_seconds']==3600 for arm in 'ABCD'))
            self.assertTrue(all((Path(tmp)/'meta-agent/formal/ZrS2/2026111901'/arm/'winner-selection.json').exists() for arm in 'ABCD'))

if __name__=='__main__':unittest.main()
